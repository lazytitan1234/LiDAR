---

# Floorplan to 3D  
Convert architectural floor plans into simplified 3D models for Unity and other engines.

## Overview  
This repository contains a set of Python tools that help you turn 2D floor plan images into lightweight 3D geometry.  
You can either **manually trace** your floor plans for maximum control, or use the **auto‑detection** workflow for faster results.

The workflow produces:
- JSON trace files (one per floor)
- A simplified 3D model of the building
- OBJ and GLB exports ready for Unity

---

## Features  
### Manual Tracing (`floorplan_to_3d.py` / `floorplan_to_3d_v2.py`)
- Click to trace:
  - Outer boundary  
  - Voids / openings  
  - Walls  
  - Shelf zones / study zones  
- Saves each floor as a JSON trace file  
- Builds a clean, simplified 3D model  
- Exports `.obj` and `.glb`

This approach avoids unreliable “magic” inference and gives you clean geometry for Unity.

### Automatic Extraction (`auto_floorplan_to_3d.py`)
- Detects walls and boundaries automatically using OpenCV  
- Converts the detected geometry into 3D  
- Exports OBJ/GLB per floor  

---

## Installation  
Install the required dependencies:

```bash
pip install numpy matplotlib shapely trimesh pillow pyglet mapbox-earcut
```

For the auto‑floorplan workflow:

```bash
pip install opencv-python numpy shapely trimesh matplotlib pillow mapbox-earcut pyglet
```

---

## Manual Tracing Workflow

### 1. Trace Floor 2
```bash
python floorplan_to_3d.py trace \
  --image "Second Floor Plan - Level 2 05.02_p1.png" \
  --output floor2_trace.json \
  --floor-name level2 \
  --elevation 0
```

### 2. Trace Floor 3
```bash
python floorplan_to_3d.py trace \
  --image "Third Floor Plan - Level 3 05_p1.png" \
  --output floor3_trace.json \
  --floor-name level3 \
  --elevation 3.5
```

### 3. Build the 3D Model
```bash
python floorplan_to_3d.py build \
  --inputs floor2_trace.json floor3_trace.json \
  --output-dir exports
```

This produces:

```
exports/library_model.obj
exports/library_model.glb
```

---

## Version 2 (Improved Tracing & Building)

### Trace floors
```bash
python floorplan_to_3d_v2.py trace --image "Second Floor Plan - Level 2 05.02_p1.png" --output floor2_trace.json --floor-name level2 --elevation 0
python floorplan_to_3d_v2.py trace --image "Third Floor Plan - Level 3 05_p1.png" --output floor3_trace.json --floor-name level3 --elevation 3.5
```

### Build model
```bash
python floorplan_to_3d_v2.py build --inputs floor2_trace.json floor3_trace.json --output-dir exports
```

---

## Automatic Floor Plan Workflow

### Floor 2
```bash
python auto_floorplan_to_3d.py \
  --image "Second Floor Plan - Level 2 05.02_p1.png" \
  --scale-m-per-px 0.02 \
  --floor-name level2 \
  --elevation 0 \
  --output-dir exports_level2
```

### Floor 3
```bash
python auto_floorplan_to_3d.py \
  --image "Third Floor Plan - Level 3 05_p1.png" \
  --scale-m-per-px 0.02 \
  --floor-name level3 \
  --elevation 3.5 \
  --output-dir exports_level3
```

---