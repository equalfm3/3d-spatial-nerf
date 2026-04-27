# Sample Scene Data

This directory is for multi-view scene images. The training script generates
synthetic data automatically when no external data is provided.

## Expected Format

For real scenes, place images and camera poses here:

```
sample_scene/
├── images/          # PNG images from different viewpoints
│   ├── 000.png
│   ├── 001.png
│   └── ...
├── transforms.json  # Camera intrinsics and extrinsics (NeRF format)
└── points.ply       # Optional point cloud for PointNet demos
```

## Generating Synthetic Data

The training script creates synthetic multi-view data automatically:

```bash
python -m src.nerf.train --iterations 200
```

## Public Datasets

Compatible datasets for testing:
- **NeRF Synthetic**: Blender-rendered objects (chair, drums, lego, etc.)
- **LLFF**: Real forward-facing scenes
- **Mip-NeRF 360**: Unbounded real-world scenes
