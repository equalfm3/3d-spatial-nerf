# 3D Scene Understanding & NeRF

Neural Radiance Fields (NeRF) implementation from scratch, plus point cloud processing, 3D object detection, and spatial reasoning. Renders novel views from sparse input images.

## What This Covers

- NeRF from scratch: positional encoding, MLP, volume rendering
- Ray marching and hierarchical sampling
- Point cloud processing: PointNet-style classification
- 3D bounding box estimation
- Spatial reasoning: relative position, containment, distance
- Novel view synthesis and depth map extraction
- Training on synthetic and real scenes

## Structure

```
├── src/
│   ├── nerf/
│   │   ├── model.py           # NeRF MLP architecture
│   │   ├── rendering.py       # Volume rendering equation
│   │   ├── rays.py            # Ray generation & sampling
│   │   ├── positional.py      # Positional encoding
│   │   └── train.py           # NeRF training loop
│   ├── point_cloud/
│   │   ├── pointnet.py        # PointNet classifier
│   │   ├── processing.py      # Point cloud utilities
│   │   └── detection.py       # 3D bounding box detection
│   ├── spatial/
│   │   ├── reasoning.py       # Spatial relationship reasoning
│   │   └── transforms.py      # 3D transformations
│   └── visualization/
│       ├── renderer.py        # Novel view rendering
│       └── depth_map.py       # Depth map extraction
├── data/
│   └── sample_scene/          # Sample multi-view images
├── configs/
│   └── nerf_config.yaml
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
# Train NeRF on sample scene
python -m src.nerf.train --config configs/nerf_config.yaml --data data/sample_scene/
# Render novel views
python -m src.visualization.renderer --checkpoint outputs/nerf/best.pt --num_views 10
# Point cloud classification
python -m src.point_cloud.pointnet --data data/sample_scene/points.ply
```
