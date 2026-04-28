# 3D Scene Understanding & NeRF

Neural Radiance Fields (NeRF) implementation from scratch with point cloud processing, 3D object detection, and spatial reasoning — rendering photorealistic novel views from sparse input images.

## Theory & Background

### Core Concept

Imagine you have a handful of photos of a room taken from different angles. NeRF learns a continuous 3D representation of that scene — not as a mesh or voxel grid, but as a function that maps any 3D point and viewing direction to a color and opacity. Once trained, you can synthesize the view from any camera position, including ones you never photographed.

The key insight is that a neural network can memorize an entire scene's appearance by overfitting to a set of posed images. By combining this with classical volume rendering, NeRF produces photorealistic images with view-dependent effects like reflections and translucency. This project extends the core NeRF pipeline with point cloud processing (PointNet), 3D bounding box detection, and spatial reasoning over detected objects.

### How It Works

The pipeline starts with posed multi-view images. For each pixel, a camera ray is cast into the scene. Points are sampled along each ray, encoded with high-frequency positional encoding, and fed through an MLP that predicts color and density. Volume rendering composites these predictions into a final pixel color. Training minimizes the photometric error between rendered and ground-truth pixels.

```mermaid
flowchart TD
    A[Multi-View Images + Camera Poses] --> B[Ray Generation]
    B --> C[Stratified Sampling Along Rays]
    C --> D[Positional Encoding]
    D --> E[NeRF MLP]
    E --> F[RGB + Density Per Sample]
    F --> G[Volume Rendering]
    G --> H[Rendered Pixel Color + Depth]
    H --> I{Photometric Loss}
    I --> |Backprop| E
    G --> J[Depth Map Extraction]
    J --> K[Point Cloud Back-Projection]
    K --> L[PointNet Classification]
    K --> M[3D Bounding Box Detection]
    M --> N[Spatial Reasoning]
```

### Positional Encoding

Raw 3D coordinates are low-dimensional, and MLPs struggle to learn high-frequency details from them — a phenomenon known as spectral bias. Positional encoding lifts each coordinate into a higher-dimensional space using sinusoidal functions at exponentially increasing frequencies, enabling the network to represent sharp edges and fine textures.

For a scalar input $x$, the encoding with $L$ frequency bands is:

```math
\gamma(x) = \left[\sin(2^0 \pi x),\; \cos(2^0 \pi x),\; \ldots,\; \sin(2^{L-1} \pi x),\; \cos(2^{L-1} \pi x)\right]
```

The implementation uses $L = 10$ for positions (producing $2 \times 10 \times 3 = 60$ features plus the raw 3 coordinates = 63 total) and $L = 4$ for viewing directions (27 total). This asymmetry reflects the fact that spatial detail requires more frequency bands than view-dependent appearance.

### Volume Rendering Equation

Volume rendering composites color and density samples along each ray into a single pixel color. The continuous integral is approximated by a discrete sum over $N$ samples:

```math
\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \left(1 - \exp(-\sigma_i \delta_i)\right) \mathbf{c}_i, \quad \text{where} \quad T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)
```

Here $\sigma_i$ is the volume density at sample $i$, $\mathbf{c}_i$ is the predicted color, $\delta_i = t_{i+1} - t_i$ is the distance between adjacent samples, and $T_i$ is the accumulated transmittance — the probability that the ray travels from the camera to sample $i$ without being absorbed. Expected depth is computed analogously as $\hat{D}(\mathbf{r}) = \sum_i T_i (1 - \exp(-\sigma_i \delta_i))\, t_i$.

### Hierarchical Sampling

Uniform sampling wastes computation in empty space. The implementation uses a two-stage strategy: a coarse pass with stratified sampling (uniform bins with random jitter), followed by importance sampling that concentrates fine samples where the coarse network predicted high density. This is implemented via inverse CDF sampling over the coarse rendering weights.

```mermaid
sequenceDiagram
    participant Camera
    participant Coarse as Coarse Network
    participant Fine as Fine Network
    participant Renderer

    Camera->>Coarse: Generate rays + stratified samples (64 pts)
    Coarse->>Coarse: MLP forward pass → σ, c per sample
    Coarse->>Renderer: Volume render → weights per sample
    Renderer->>Fine: Importance sample (64 additional pts)
    Fine->>Fine: MLP forward pass on all 128 pts
    Fine->>Renderer: Volume render → final RGB + depth
    Renderer->>Camera: Rendered image
```

### PointNet Architecture

Point clouds are unordered sets — any permutation of points represents the same shape. PointNet achieves permutation invariance through a symmetric aggregation function (max pooling) over per-point features. An optional T-Net predicts an alignment transformation to make the network invariant to rigid transformations.

The architecture applies shared MLPs (implemented as 1D convolutions) to extract per-point features of dimension 64 → 128 → 256, then max-pools across all points to produce a single global feature vector. A classification head maps this to class logits. The T-Net regularization loss encourages the predicted transformation to be orthogonal:

```math
\mathcal{L}_{\text{reg}} = \frac{1}{B} \sum_{b=1}^{B} \left\| \mathbf{A}_b \mathbf{A}_b^\top - \mathbf{I} \right\|_F^2
```

where $\mathbf{A}_b$ is the predicted transformation matrix for batch element $b$.

### NeRF Training Pipeline

```mermaid
stateDiagram-v2
    [*] --> DataLoading: Load multi-view images + poses
    DataLoading --> RayGeneration: Generate all camera rays
    RayGeneration --> Training: Random ray batch sampling
    Training --> CoarsePass: Stratified sampling + MLP
    CoarsePass --> FinePass: Importance sampling + MLP
    FinePass --> LossComputation: MSE(rendered, target)
    LossComputation --> ParameterUpdate: Adam optimizer step
    ParameterUpdate --> Training: Next batch
    ParameterUpdate --> Converged: PSNR plateau
    Converged --> Rendering: Novel view synthesis
    Rendering --> DepthExtraction: Depth map generation
    DepthExtraction --> PointCloudReconstruction: Back-projection
    PointCloudReconstruction --> [*]
```

### Spatial Reasoning

Once objects are detected in the reconstructed point cloud, the spatial reasoning module computes qualitative relationships between them: above/below, left/right, in front/behind, containment, support, and proximity. These are determined by comparing bounding box centers and extents along each axis, with configurable thresholds for relationship classification.

```mermaid
gantt
    title NeRF Scene Understanding Pipeline
    dateFormat X
    axisFormat %s

    section Data Preparation
        Load images + poses       :0, 2
        Generate camera rays      :2, 3

    section NeRF Training
        Coarse network training   :3, 8
        Fine network training     :5, 10

    section 3D Reconstruction
        Render depth maps         :10, 12
        Back-project to points    :12, 13
        Estimate normals          :13, 14

    section Scene Understanding
        PointNet classification   :14, 16
        3D bounding box detection :16, 18
        Spatial reasoning         :18, 19
```

### Tradeoffs and Alternatives

**NeRF vs. mesh-based reconstruction**: NeRF produces photorealistic view-dependent effects but is slow to render (requires many MLP queries per pixel). Mesh-based methods (COLMAP, MVS) are faster at inference but struggle with reflections and transparency.

**Positional encoding vs. hash grids**: The original sinusoidal encoding works well but limits resolution. Instant-NGP uses multi-resolution hash grids for 100× faster training. This implementation uses the classical approach for clarity.

**PointNet vs. PointNet++**: PointNet ignores local structure — it processes each point independently before pooling. PointNet++ adds hierarchical grouping for better local feature extraction, at the cost of complexity.

**Stratified vs. proposal networks**: Hierarchical sampling with two networks is the original NeRF approach. Mip-NeRF 360 and Zip-NeRF use proposal networks for more efficient sampling, but the two-pass strategy remains the clearest to implement and understand.

### Key References

- Mildenhall et al., "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis" (2020) — [arXiv](https://arxiv.org/abs/2003.08934)
- Qi et al., "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation" (2017) — [arXiv](https://arxiv.org/abs/1612.00593)
- Müller et al., "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" (2022) — [arXiv](https://arxiv.org/abs/2201.05989)
- Barron et al., "Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields" (2022) — [arXiv](https://arxiv.org/abs/2111.12077)

## Real-World Applications

Neural radiance fields and 3D scene understanding are moving from research into production across industries that need to capture, reconstruct, or reason about physical spaces.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Real Estate & Architecture | Virtual property tours from phone photos; generate walkthroughs without 3D scanning equipment | Reduces staging costs by 60–80%; enables remote viewing for international buyers |
| E-Commerce | Product visualization from a few photos; customers rotate and inspect items in 3D | Increases conversion rates 20–40% by reducing uncertainty about physical products |
| Robotics & Autonomous Vehicles | Build 3D scene representations for navigation; spatial reasoning for object manipulation | Enables robots to understand spatial relationships ("cup is on the table") for task planning |
| Film & Visual Effects | Capture real locations as neural scenes; relight and composite virtual objects seamlessly | Cuts on-location reshoots; enables photorealistic set extensions from reference photos |
| Cultural Heritage | Digitize artifacts and historical sites from photographs for preservation and virtual access | Creates permanent digital records of fragile sites; enables worldwide virtual museum access |

## Project Structure

```
├── src/
│   ├── nerf/
│   │   ├── model.py           # NeRF MLP architecture (skip connections, density/color heads)
│   │   ├── rendering.py       # Volume rendering equation (transmittance, compositing)
│   │   ├── rays.py            # Ray generation, stratified & importance sampling
│   │   ├── positional.py      # Sinusoidal positional encoding
│   │   └── train.py           # Training loop with synthetic data generation
│   ├── point_cloud/
│   │   ├── pointnet.py        # PointNet classifier with T-Net alignment
│   │   ├── processing.py      # Point cloud utilities (FPS, voxel downsample, normals)
│   │   └── detection.py       # 3D bounding box detection (AABB, OBB, neural detector)
│   ├── spatial/
│   │   ├── reasoning.py       # Spatial relationship reasoning (above, contains, supports)
│   │   └── transforms.py      # 3D transforms (Euler, axis-angle, quaternion, look-at)
│   └── visualization/
│       ├── renderer.py        # Novel view rendering and spiral camera paths
│       └── depth_map.py       # Depth extraction, colormap visualization, back-projection
├── data/
│   └── sample_scene/          # Sample multi-view images
├── configs/
│   └── nerf_config.yaml       # Training and rendering configuration
├── notebooks/
│   └── walkthrough.ipynb      # Interactive walkthrough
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

## Implementation Details

### What makes this non-trivial

- **Volume rendering from scratch**: The discrete volume rendering equation is implemented with numerically stable transmittance computation using cumulative products, handling the infinite last delta and white background compositing correctly.

- **Hierarchical sampling via inverse CDF**: Importance sampling builds a CDF from coarse rendering weights and uses `torch.searchsorted` for efficient inverse CDF lookup, with careful clamping to avoid out-of-bounds indexing at distribution boundaries.

- **PointNet permutation invariance**: The max-pool aggregation over per-point features is the key design choice — it's the simplest symmetric function that provably approximates any continuous set function. The T-Net regularization loss prevents the alignment transform from collapsing.

- **Spatial reasoning with bounding boxes**: Computing qualitative spatial relations (above, contains, supports) requires careful threshold calibration. Support detection checks both vertical proximity and horizontal overlap in the XZ plane, not just center-to-center distance.

- **Depth-to-point-cloud pipeline**: Back-projecting depth maps into world-space point clouds requires correct handling of camera intrinsics (focal length, principal point) and extrinsics (camera-to-world transform), with invalid depth filtering.
