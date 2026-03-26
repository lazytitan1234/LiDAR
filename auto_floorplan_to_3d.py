
#!/usr/bin/env python3
"""
auto_floorplan_to_3d.py

Semi-automatic floor-plan to 3D model generator.

What it does
------------
1. Loads a floor plan PNG/JPG.
2. Detects dark linework from the drawing.
3. Tries to estimate:
   - outer floor boundary
   - internal wall-like regions
   - possible void/opening regions
4. Extrudes the result into a simplified 3D model.
5. Exports OBJ and GLB for Unity.
6. Saves preview images so you can inspect what was detected.

This is NOT a perfect one-click BIM/floorplan parser.
It is a best-effort automatic first pass designed to reduce manual tracing.

Install
-------
pip install opencv-python numpy shapely trimesh matplotlib pillow mapbox-earcut pyglet

Example
-------
python auto_floorplan_to_3d.py ^
  --image "Second Floor Plan - Level 2 05.02_p1.png" ^
  --scale-m-per-px 0.02 ^
  --floor-name level2 ^
  --elevation 0 ^
  --output-dir exports_level2

Then do the same for floor 3:
python auto_floorplan_to_3d.py ^
  --image "Third Floor Plan - Level 3 05_p1.png" ^
  --scale-m-per-px 0.02 ^
  --floor-name level3 ^
  --elevation 3.5 ^
  --output-dir exports_level3

Notes on scale
--------------
You need to provide --scale-m-per-px manually.
If an 8.100 m grid line on the drawing spans 405 pixels, then:
scale-m-per-px = 8.1 / 405 = 0.02

Outputs
-------
- detected_binary.png
- detected_boundary.png
- detected_walls.png
- detected_voids.png
- <floor_name>.obj
- <floor_name>.glb
- detection_data.json

Tips
----
- Clean floor plans work best.
- Text and dimension strings can confuse detection.
- Use this as a first pass, then refine in Blender or Unity if needed.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import trimesh
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union


def ensure_polygon_valid(poly: Polygon):
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0:
        return None
    return poly


def largest_contour(binary_img):
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def contour_to_polygon(contour, image_height, scale_m_per_px):
    pts = contour[:, 0, :]
    coords = []
    for x_px, y_px in pts:
        x_m = float(x_px) * scale_m_per_px
        y_m = float(image_height - y_px) * scale_m_per_px
        coords.append((x_m, y_m))
    poly = Polygon(coords)
    return ensure_polygon_valid(poly)


def mask_to_polygons(mask, image_height, scale_m_per_px, min_area_px=500):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area_px:
            continue
        poly = contour_to_polygon(c, image_height, scale_m_per_px)
        if poly is not None:
            polys.append(poly)
    return polys


def save_image(path, img):
    path = Path(path)
    if len(img.shape) == 2:
        cv2.imwrite(str(path), img)
    else:
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def preprocess_floorplan(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Dark drawing lines on light background
    _, binary_inv = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY_INV)

    # Remove tiny specks
    kernel_small = np.ones((2, 2), np.uint8)
    clean = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, kernel_small, iterations=1)

    # Strengthen connected linework
    kernel_close = np.ones((3, 3), np.uint8)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_close, iterations=1)

    return gray, clean


def detect_outer_boundary(binary_inv):
    # Dilate to connect outer shell better
    kernel = np.ones((7, 7), np.uint8)
    thick = cv2.dilate(binary_inv, kernel, iterations=2)

    contour = largest_contour(thick)
    if contour is None:
        return None, thick

    return contour, thick


def detect_wall_regions(binary_inv, boundary_mask):
    # Keep linework inside the boundary
    interior = cv2.bitwise_and(binary_inv, boundary_mask)

    # Connect line-like regions into thicker masses
    k1 = np.ones((5, 5), np.uint8)
    walls = cv2.dilate(interior, k1, iterations=2)
    walls = cv2.morphologyEx(walls, cv2.MORPH_CLOSE, k1, iterations=2)

    # Remove huge filled area by intersecting with original line presence
    walls = cv2.bitwise_and(walls, cv2.dilate(binary_inv, np.ones((3, 3), np.uint8), iterations=1))
    return walls


def detect_voids(boundary_mask, walls_mask):
    # Candidate open areas = inside boundary but not in walls/linework
    boundary_filled = (boundary_mask > 0).astype(np.uint8) * 255
    occupied = cv2.dilate(walls_mask, np.ones((9, 9), np.uint8), iterations=1)
    open_space = cv2.subtract(boundary_filled, occupied)

    # Remove the outside if any leakage remains by opening
    open_space = cv2.morphologyEx(open_space, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    return open_space


def extrude_polygon(poly, height, z_base=0.0):
    mesh = trimesh.creation.extrude_polygon(poly, height)
    mesh.apply_translation([0, 0, z_base])
    return mesh


def polygons_to_feature(meshes, polys, height, z_base, prefix):
    for idx, poly in enumerate(polys, start=1):
        poly = ensure_polygon_valid(poly)
        if poly is None:
            continue

        if isinstance(poly, MultiPolygon):
            for j, subpoly in enumerate(poly.geoms, start=1):
                subpoly = ensure_polygon_valid(subpoly)
                if subpoly is None:
                    continue
                meshes.append((f"{prefix}_{idx}_{j}", extrude_polygon(subpoly, height, z_base)))
        else:
            meshes.append((f"{prefix}_{idx}", extrude_polygon(poly, height, z_base)))


def polygon_to_jsonable(poly):
    if isinstance(poly, MultiPolygon):
        return [list(map(list, p.exterior.coords)) for p in poly.geoms]
    return [list(map(list, poly.exterior.coords))]


def preview_detection(image_bgr, boundary_contour, wall_mask, void_mask, out_dir):
    h, w = image_bgr.shape[:2]

    # Boundary preview
    boundary_vis = image_bgr.copy()
    if boundary_contour is not None:
        cv2.drawContours(boundary_vis, [boundary_contour], -1, (0, 0, 255), 3)

    # Wall preview
    walls_vis = cv2.cvtColor(wall_mask, cv2.COLOR_GRAY2BGR)
    walls_vis[wall_mask > 0] = (0, 255, 0)

    # Void preview
    void_vis = cv2.cvtColor(void_mask, cv2.COLOR_GRAY2BGR)
    void_vis[void_mask > 0] = (255, 0, 0)

    save_image(out_dir / "detected_boundary.png", cv2.cvtColor(boundary_vis, cv2.COLOR_BGR2RGB))
    save_image(out_dir / "detected_walls.png", cv2.cvtColor(walls_vis, cv2.COLOR_BGR2RGB))
    save_image(out_dir / "detected_voids.png", cv2.cvtColor(void_vis, cv2.COLOR_BGR2RGB))


def main():
    parser = argparse.ArgumentParser(description="Semi-automatic floor plan to 3D generator.")
    parser.add_argument("--image", required=True, help="Path to floor plan image")
    parser.add_argument("--scale-m-per-px", required=True, type=float, help="Meters per pixel")
    parser.add_argument("--floor-name", default="floor", help="Floor name")
    parser.add_argument("--elevation", type=float, default=0.0, help="Base elevation in meters")
    parser.add_argument("--slab-thickness", type=float, default=0.20, help="Floor slab thickness in meters")
    parser.add_argument("--wall-height", type=float, default=2.80, help="Wall height in meters")
    parser.add_argument("--wall-min-area-px", type=int, default=800, help="Minimum wall polygon area in pixels")
    parser.add_argument("--void-min-area-px", type=int, default=3000, help="Minimum void polygon area in pixels")
    parser.add_argument("--output-dir", required=True, help="Output folder")
    args = parser.parse_args()

    image_path = Path(args.image)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = image_bgr.shape[:2]
    scale = args.scale_m_per_px

    gray, binary_inv = preprocess_floorplan(image_bgr)
    save_image(out_dir / "detected_binary.png", binary_inv)

    boundary_contour, thick = detect_outer_boundary(binary_inv)
    if boundary_contour is None:
        raise RuntimeError("Could not detect outer boundary.")

    boundary_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(boundary_mask, [boundary_contour], -1, 255, thickness=cv2.FILLED)

    walls_mask = detect_wall_regions(binary_inv, boundary_mask)
    void_mask = detect_voids(boundary_mask, walls_mask)

    preview_detection(image_bgr, boundary_contour, walls_mask, void_mask, out_dir)

    boundary_poly = contour_to_polygon(boundary_contour, h, scale)
    if boundary_poly is None:
        raise RuntimeError("Detected boundary polygon is invalid.")

    wall_polys = mask_to_polygons(walls_mask, h, scale, min_area_px=args.wall_min_area_px)
    void_polys = mask_to_polygons(void_mask, h, scale, min_area_px=args.void_min_area_px)

    # Remove wall polys that are obviously too large (likely the whole floor mass)
    filtered_wall_polys = []
    boundary_area = boundary_poly.area
    for p in wall_polys:
        if p.area < boundary_area * 0.35:
            filtered_wall_polys.append(p)
    wall_polys = filtered_wall_polys

    if void_polys:
        boundary_cut = boundary_poly.difference(unary_union(void_polys))
        boundary_cut = ensure_polygon_valid(boundary_cut)
        if boundary_cut is None:
            boundary_cut = boundary_poly
    else:
        boundary_cut = boundary_poly

    meshes = []
    polygons_to_feature(meshes, [boundary_cut], args.slab_thickness, args.elevation, f"{args.floor_name}_slab")
    polygons_to_feature(meshes, wall_polys, args.wall_height, args.elevation + args.slab_thickness, f"{args.floor_name}_wall")

    scene = trimesh.Scene()
    for name, mesh in meshes:
        scene.add_geometry(mesh, node_name=name)

    obj_path = out_dir / f"{args.floor_name}.obj"
    glb_path = out_dir / f"{args.floor_name}.glb"
    json_path = out_dir / "detection_data.json"

    obj_text = trimesh.exchange.obj.export_obj(scene)
    obj_path.write_text(obj_text, encoding="utf-8")

    glb_bytes = scene.export(file_type="glb")
    glb_path.write_bytes(glb_bytes)

    data = {
        "floor_name": args.floor_name,
        "image_path": str(image_path),
        "image_size_px": [w, h],
        "scale_m_per_px": scale,
        "elevation_m": args.elevation,
        "slab_thickness_m": args.slab_thickness,
        "wall_height_m": args.wall_height,
        "boundary_polygon_m": polygon_to_jsonable(boundary_poly),
        "boundary_after_voids_m": polygon_to_jsonable(boundary_cut),
        "wall_polygon_count": len(wall_polys),
        "void_polygon_count": len(void_polys),
        "wall_polygons_m": [polygon_to_jsonable(p) for p in wall_polys],
        "void_polygons_m": [polygon_to_jsonable(p) for p in void_polys],
    }
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"Done.")
    print(f"OBJ: {obj_path}")
    print(f"GLB: {glb_path}")
    print(f"Detection JSON: {json_path}")
    print(f"Preview images saved in: {out_dir}")


if __name__ == "__main__":
    main()
