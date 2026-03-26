
#!/usr/bin/env python3
"""
floorplan_to_3d.py

Create a simplified 3D library model from floor plan images.

What this script does
---------------------
1. TRACE MODE:
   - Opens a floor plan image.
   - Lets you click polygons on top of the image:
       * outer boundary
       * voids / cutouts / stairs opening
       * walls (as solid polygons)
       * shelves / furniture / study zones (as simple solid polygons)
   - Saves everything into a JSON file.

2. BUILD MODE:
   - Reads the JSON file.
   - Converts traced polygons from pixels to meters.
   - Extrudes them into a 3D model using trimesh + shapely.
   - Exports OBJ and GLB for Unity.

Install
-------
pip install numpy matplotlib shapely trimesh pillow pyglet mapbox-earcut

Examples
--------
# Trace floor 2
python floorplan_to_3d.py trace --image "Second Floor Plan - Level 2 05.02_p1.png" --output floor2_trace.json --floor-name level2

# Trace floor 3
python floorplan_to_3d.py trace --image "Third Floor Plan - Level 3 05_p1.png" --output floor3_trace.json --floor-name level3

# Build combined 3D model
python floorplan_to_3d.py build --inputs floor2_trace.json floor3_trace.json --output-dir exports

Unity notes
-----------
- Import the .glb or .obj from the exports folder.
- Use the simplified model for navigation, node placement, and treasure-hunt logic.
- This is a layout model, not a photorealistic scan.
"""

import argparse
import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.ops import unary_union


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class SolidSpec:
    name: str
    polygon_px: List[List[float]]
    height_m: float
    base_z_m: float
    kind: str  # wall, shelf, table_zone, room_block, misc


@dataclass
class FloorTrace:
    floor_name: str
    image_path: str
    image_width_px: int
    image_height_px: int

    # Calibration
    # Clicked points in image space that correspond to a known real-world distance.
    calibration_p1_px: Optional[List[float]]
    calibration_p2_px: Optional[List[float]]
    calibration_distance_m: Optional[float]

    # Floor placement
    elevation_m: float
    slab_thickness_m: float
    wall_default_height_m: float

    # Geometry
    outer_boundary_px: List[List[float]]
    voids_px: List[List[List[float]]]
    solids: List[SolidSpec]


# -----------------------------
# Tracing helper UI
# -----------------------------

class PolygonTracer:
    def __init__(self, image: np.ndarray, title: str):
        self.image = image
        self.title = title
        self.points: List[Tuple[float, float]] = []
        self.finished = False
        self.cancelled = False

        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        self.ax.imshow(image)
        self.ax.set_title(title)
        self.ax.axis("on")

        self.scatter = None
        self.line = None

        self.cid_click = self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.cid_key = self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.instructions = (
            "Left click: add point | Right click: undo last point | "
            "Enter: finish polygon | Esc: cancel"
        )
        self.ax.text(
            0.01,
            0.99,
            self.instructions,
            transform=self.ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    def on_click(self, event):
        if event.inaxes != self.ax:
            return

        if event.button == 1:  # left click
            self.points.append((event.xdata, event.ydata))
            self.redraw()
        elif event.button == 3:  # right click
            if self.points:
                self.points.pop()
                self.redraw()

    def on_key(self, event):
        if event.key == "enter":
            if len(self.points) >= 3:
                self.finished = True
                plt.close(self.fig)
        elif event.key == "escape":
            self.cancelled = True
            plt.close(self.fig)

    def redraw(self):
        if self.scatter:
            self.scatter.remove()
        if self.line:
            self.line.remove()

        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]

        self.scatter = self.ax.scatter(xs, ys, c="red", s=30)
        if len(self.points) >= 2:
            self.line, = self.ax.plot(xs, ys, c="yellow", linewidth=2)

        self.fig.canvas.draw_idle()

    def run(self) -> Optional[List[List[float]]]:
        plt.show()
        if self.cancelled or not self.finished:
            return None
        return [[float(x), float(y)] for x, y in self.points]



class PointPicker:
    def __init__(self, image: np.ndarray, title: str):
        self.image = image
        self.title = title
        self.point = None
        self.cancelled = False

        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        self.ax.imshow(image)
        self.ax.set_title(title)
        self.ax.axis("on")

        self.marker = None

        self.cid_click = self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.cid_key = self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.instructions = "Left click: choose point | Enter: confirm point | Esc: cancel"
        self.ax.text(
            0.01,
            0.99,
            self.instructions,
            transform=self.ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    def on_click(self, event):
        if event.inaxes != self.ax:
            return
        if event.button == 1:
            self.point = (event.xdata, event.ydata)
            self.redraw()

    def on_key(self, event):
        if event.key == "enter":
            if self.point is not None:
                plt.close(self.fig)
        elif event.key == "escape":
            self.cancelled = True
            plt.close(self.fig)

    def redraw(self):
        if self.marker:
            self.marker.remove()
        if self.point is not None:
            self.marker = self.ax.scatter([self.point[0]], [self.point[1]], c="cyan", s=80)
        self.fig.canvas.draw_idle()

    def run(self):
        plt.show()
        if self.cancelled or self.point is None:
            return None
        return [float(self.point[0]), float(self.point[1])]


def load_image_for_matplotlib(path: Path) -> np.ndarray:
    img = plt.imread(path)
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    return img


def prompt_yes_no(text: str, default: bool = False) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    value = input(text + suffix).strip().lower()
    if not value:
        return default
    return value in {"y", "yes"}


def trace_polygon(image: np.ndarray, title: str) -> Optional[List[List[float]]]:
    tracer = PolygonTracer(image, title)
    return tracer.run()


def pick_point(image: np.ndarray, title: str):
    picker = PointPicker(image, title)
    return picker.run()


# -----------------------------
# Geometry helpers
# -----------------------------

def polygon_px_to_m(polygon_px: List[List[float]], scale_m_per_px: float, image_height_px: int) -> List[List[float]]:
    """
    Convert image pixel coordinates to a right-handed XY plane in meters.

    Image origin is top-left, Y goes downward.
    3D model origin here uses bottom-left-like orientation:
    - X increases right
    - Y increases upward
    """
    out = []
    for x_px, y_px in polygon_px:
        x_m = x_px * scale_m_per_px
        y_m = (image_height_px - y_px) * scale_m_per_px
        out.append([x_m, y_m])
    return out


def valid_polygon_or_raise(poly_pts: List[List[float]], name: str) -> Polygon:
    poly = Polygon(poly_pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0:
        raise ValueError(f"Invalid polygon for {name}.")
    return poly


def make_extruded_mesh_from_polygon(poly_2d: Polygon, height: float, z_base: float = 0.0) -> trimesh.Trimesh:
    mesh = trimesh.creation.extrude_polygon(poly_2d, height)
    mesh.apply_translation([0, 0, z_base])
    return mesh


def make_scene_axis(axis_length: float = 5.0) -> trimesh.Scene:
    scene = trimesh.Scene()
    axis = trimesh.creation.axis(origin_size=0.03, axis_length=axis_length)
    scene.add_geometry(axis, node_name="axis")
    return scene


def compute_scale_from_calibration(
    p1_px: List[float], p2_px: List[float], known_distance_m: float
) -> float:
    dx = p2_px[0] - p1_px[0]
    dy = p2_px[1] - p1_px[1]
    dist_px = math.hypot(dx, dy)
    if dist_px <= 0:
        raise ValueError("Calibration points must not be identical.")
    return known_distance_m / dist_px


# -----------------------------
# Trace mode
# -----------------------------

def run_trace_mode(args):
    image_path = Path(args.image)
    output_path = Path(args.output)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = load_image_for_matplotlib(image_path)
    h, w = image.shape[:2]

    floor_name = args.floor_name or image_path.stem
    elevation_m = float(args.elevation)
    slab_thickness_m = float(args.slab_thickness)
    wall_default_height_m = float(args.wall_height)

    print("\n--- TRACE MODE ---")
    print(f"Image: {image_path}")
    print(f"Floor name: {floor_name}")
    print(f"Image size: {w} x {h}")
    print("\nYou will now click important polygons on the plan.")

    print("\nStep 1: Trace outer boundary of this floor.")
    outer = trace_polygon(image, f"{floor_name} - Trace OUTER BOUNDARY")
    if outer is None:
        print("Tracing cancelled.")
        return

    print("\nStep 2: Calibration.")
    print("Choose two points on the drawing where you know the real-world distance.")
    print("Example: the 8.100m grid spacing shown on the plan.")
    cal1 = pick_point(image, f"{floor_name} - Click 1st calibration point, then Enter")
    if cal1 is None:
        print("Calibration cancelled or invalid.")
        return
    cal2 = pick_point(image, f"{floor_name} - Click 2nd calibration point, then Enter")
    if cal2 is None:
        print("Calibration cancelled or invalid.")
        return

    try:
        known_distance_m = float(input("Enter the real-world distance between those two points in meters (example 8.1): ").strip())
    except ValueError:
        print("Invalid number.")
        return

    voids = []
    print("\nStep 3: Trace voids / stair openings / cutouts.")
    while prompt_yes_no("Add a void polygon?", default=False):
        poly = trace_polygon(image, f"{floor_name} - Trace VOID polygon")
        if poly is None:
            break
        voids.append(poly)

    solids = []

    print("\nStep 4: Trace wall polygons.")
    while prompt_yes_no("Add an internal wall polygon?", default=False):
        poly = trace_polygon(image, f"{floor_name} - Trace WALL polygon")
        if poly is None:
            break
        name = input("Wall name: ").strip() or f"wall_{len(solids)+1}"
        solids.append(
            SolidSpec(
                name=name,
                polygon_px=poly,
                height_m=wall_default_height_m,
                base_z_m=slab_thickness_m,
                kind="wall",
            )
        )

    print("\nStep 5: Trace shelves / desks / study areas / room blocks.")
    while prompt_yes_no("Add a furniture/zone polygon?", default=False):
        poly = trace_polygon(image, f"{floor_name} - Trace SHELF / ZONE polygon")
        if poly is None:
            break
        name = input("Object name: ").strip() or f"solid_{len(solids)+1}"
        kind = input("Kind [shelf/table_zone/room_block/misc] (default shelf): ").strip() or "shelf"
        try:
            height_m = float(input("Height in meters (example 1.6 for shelves, 0.75 for table zone): ").strip())
        except ValueError:
            print("Invalid height, using 1.0m")
            height_m = 1.0

        solids.append(
            SolidSpec(
                name=name,
                polygon_px=poly,
                height_m=height_m,
                base_z_m=slab_thickness_m,
                kind=kind,
            )
        )

    floor_data = FloorTrace(
        floor_name=floor_name,
        image_path=str(image_path),
        image_width_px=w,
        image_height_px=h,
        calibration_p1_px=cal1,
        calibration_p2_px=cal2,
        calibration_distance_m=known_distance_m,
        elevation_m=elevation_m,
        slab_thickness_m=slab_thickness_m,
        wall_default_height_m=wall_default_height_m,
        outer_boundary_px=outer,
        voids_px=voids,
        solids=solids,
    )

    serializable = asdict(floor_data)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    print(f"\nSaved trace file to: {output_path}")


# -----------------------------
# Build mode
# -----------------------------

def floor_trace_from_json(path: Path) -> FloorTrace:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    solids = [SolidSpec(**s) for s in data.get("solids", [])]
    return FloorTrace(
        floor_name=data["floor_name"],
        image_path=data["image_path"],
        image_width_px=data["image_width_px"],
        image_height_px=data["image_height_px"],
        calibration_p1_px=data["calibration_p1_px"],
        calibration_p2_px=data["calibration_p2_px"],
        calibration_distance_m=data["calibration_distance_m"],
        elevation_m=data["elevation_m"],
        slab_thickness_m=data["slab_thickness_m"],
        wall_default_height_m=data["wall_default_height_m"],
        outer_boundary_px=data["outer_boundary_px"],
        voids_px=data["voids_px"],
        solids=solids,
    )


def build_floor_meshes(floor: FloorTrace) -> List[Tuple[str, trimesh.Trimesh]]:
    if not floor.calibration_p1_px or not floor.calibration_p2_px or not floor.calibration_distance_m:
        raise ValueError(f"{floor.floor_name} is missing calibration data.")

    scale = compute_scale_from_calibration(
        floor.calibration_p1_px,
        floor.calibration_p2_px,
        floor.calibration_distance_m,
    )

    outer_m = polygon_px_to_m(floor.outer_boundary_px, scale, floor.image_height_px)
    outer_poly = valid_polygon_or_raise(outer_m, f"{floor.floor_name} outer boundary")

    hole_polys = []
    for i, hole_px in enumerate(floor.voids_px):
        hole_m = polygon_px_to_m(hole_px, scale, floor.image_height_px)
        hole_poly = valid_polygon_or_raise(hole_m, f"{floor.floor_name} void {i+1}")
        hole_polys.append(hole_poly)

    if hole_polys:
        slab_poly = outer_poly.difference(unary_union(hole_polys))
    else:
        slab_poly = outer_poly

    slab_mesh = make_extruded_mesh_from_polygon(
        slab_poly,
        floor.slab_thickness_m,
        z_base=floor.elevation_m,
    )

    meshes: List[Tuple[str, trimesh.Trimesh]] = [(f"{floor.floor_name}_slab", slab_mesh)]

    for solid in floor.solids:
        solid_m = polygon_px_to_m(solid.polygon_px, scale, floor.image_height_px)
        solid_poly = valid_polygon_or_raise(solid_m, f"{floor.floor_name}:{solid.name}")
        mesh = make_extruded_mesh_from_polygon(
            solid_poly,
            solid.height_m,
            z_base=floor.elevation_m + solid.base_z_m,
        )
        meshes.append((f"{floor.floor_name}_{solid.kind}_{solid.name}", mesh))

    return meshes


def export_scene(meshes: List[Tuple[str, trimesh.Trimesh]], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    scene = trimesh.Scene()
    for name, mesh in meshes:
        scene.add_geometry(mesh, node_name=name)

    obj_path = output_dir / "library_model.obj"
    glb_path = output_dir / "library_model.glb"
    preview_path = output_dir / "library_preview.png"

    # OBJ export
    obj_data = trimesh.exchange.obj.export_obj(scene)
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(obj_data)

    # GLB export
    glb_data = scene.export(file_type="glb")
    with open(glb_path, "wb") as f:
        f.write(glb_data)

    # Quick top-down preview
    try:
        png = scene.save_image(resolution=(1600, 1200), visible=True)
        with open(preview_path, "wb") as f:
            f.write(png)
    except Exception:
        # Preview can fail on some headless systems; ignore.
        pass

    print(f"Exported OBJ: {obj_path}")
    print(f"Exported GLB: {glb_path}")
    if preview_path.exists():
        print(f"Exported preview: {preview_path}")


def run_build_mode(args):
    inputs = [Path(p) for p in args.inputs]
    output_dir = Path(args.output_dir)

    all_meshes: List[Tuple[str, trimesh.Trimesh]] = []
    for path in inputs:
        floor = floor_trace_from_json(path)
        meshes = build_floor_meshes(floor)
        all_meshes.extend(meshes)
        print(f"Built floor: {floor.floor_name}")

    export_scene(all_meshes, output_dir)
    print("\nDone.")


# -----------------------------
# CLI
# -----------------------------

def build_parser():
    parser = argparse.ArgumentParser(description="Generate a simplified 3D model from floor plans.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_trace = sub.add_parser("trace", help="Trace polygons on a floor plan image and save JSON.")
    p_trace.add_argument("--image", required=True, help="Path to floor plan image")
    p_trace.add_argument("--output", required=True, help="Path to output JSON file")
    p_trace.add_argument("--floor-name", default="", help="Name of the floor, e.g. level2")
    p_trace.add_argument("--elevation", type=float, default=0.0, help="Floor base elevation in meters")
    p_trace.add_argument("--slab-thickness", type=float, default=0.20, help="Slab thickness in meters")
    p_trace.add_argument("--wall-height", type=float, default=2.80, help="Default wall height in meters")

    p_build = sub.add_parser("build", help="Build 3D model from one or more trace JSON files.")
    p_build.add_argument("--inputs", nargs="+", required=True, help="Trace JSON files")
    p_build.add_argument("--output-dir", required=True, help="Folder for OBJ/GLB exports")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "trace":
        run_trace_mode(args)
    elif args.command == "build":
        run_build_mode(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
