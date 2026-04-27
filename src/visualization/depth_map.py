"""Depth map extraction and processing from NeRF.

Extracts depth maps from volume rendering, converts them to point clouds,
and provides depth-based analysis utilities including surface reconstruction
and depth-guided spatial reasoning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import numpy as np

from ..nerf.rays import generate_rays
from ..point_cloud.processing import PointCloud


@dataclass
class DepthMap:
    """A depth map with associated camera parameters.

    Attributes:
        depth: Depth values, shape (H, W).
        rgb: Optional color image, shape (H, W, 3).
        camera_to_world: 4x4 camera-to-world matrix.
        focal_length: Camera focal length.
    """

    depth: torch.Tensor
    rgb: torch.Tensor | None
    camera_to_world: torch.Tensor
    focal_length: float

    @property
    def height(self) -> int:
        """Image height."""
        return self.depth.shape[0]

    @property
    def width(self) -> int:
        """Image width."""
        return self.depth.shape[1]


def normalize_depth(depth: torch.Tensor, near: float = 0.0, far: float = 0.0) -> torch.Tensor:
    """Normalize depth values to [0, 1] range.

    Args:
        depth: Raw depth values, shape (H, W).
        near: Minimum depth (0 = auto from data).
        far: Maximum depth (0 = auto from data).

    Returns:
        Normalized depth in [0, 1].
    """
    if near == 0.0:
        near = depth[depth > 0].min().item() if (depth > 0).any() else 0.0
    if far == 0.0:
        far = depth.max().item()

    normalized = (depth - near) / (far - near + 1e-8)
    return normalized.clamp(0, 1)


def depth_to_colormap(depth: torch.Tensor, colormap: str = "turbo") -> torch.Tensor:
    """Convert a depth map to a colored visualization.

    Maps normalized depth values through a colormap for visualization.

    Args:
        depth: Normalized depth values in [0, 1], shape (H, W).
        colormap: Colormap name ("turbo", "viridis", "magma").

    Returns:
        Colored depth image, shape (H, W, 3).
    """
    # Simple built-in colormaps (no matplotlib dependency required)
    colormaps = {
        "turbo": torch.tensor([
            [0.19, 0.07, 0.23], [0.11, 0.30, 0.78], [0.06, 0.57, 0.85],
            [0.16, 0.79, 0.58], [0.52, 0.91, 0.29], [0.84, 0.88, 0.12],
            [0.98, 0.65, 0.05], [0.95, 0.37, 0.04], [0.74, 0.13, 0.10],
        ]),
        "viridis": torch.tensor([
            [0.27, 0.00, 0.33], [0.28, 0.14, 0.45], [0.24, 0.29, 0.54],
            [0.19, 0.41, 0.56], [0.15, 0.51, 0.56], [0.12, 0.62, 0.54],
            [0.21, 0.72, 0.47], [0.56, 0.80, 0.31], [0.99, 0.91, 0.14],
        ]),
        "magma": torch.tensor([
            [0.00, 0.00, 0.02], [0.10, 0.05, 0.26], [0.27, 0.06, 0.47],
            [0.45, 0.08, 0.51], [0.63, 0.14, 0.45], [0.80, 0.25, 0.38],
            [0.93, 0.41, 0.36], [0.98, 0.63, 0.48], [0.99, 0.87, 0.72],
        ]),
    }

    lut = colormaps.get(colormap, colormaps["turbo"]).to(depth.device)
    n = lut.shape[0]

    flat = depth.flatten().clamp(0, 1) * (n - 1)
    idx_low = flat.long().clamp(0, n - 2)
    idx_high = (idx_low + 1).clamp(max=n - 1)
    frac = (flat - idx_low.float()).unsqueeze(-1)

    color = lut[idx_low] * (1 - frac) + lut[idx_high] * frac
    return color.reshape(depth.shape[0], depth.shape[1], 3)


def depth_to_point_cloud(depth_map: DepthMap) -> PointCloud:
    """Back-project a depth map into a 3D point cloud.

    Uses camera intrinsics and extrinsics to unproject each pixel
    with a valid depth value into world-space 3D coordinates.

    Args:
        depth_map: Depth map with camera parameters.

    Returns:
        Point cloud in world coordinates.
    """
    H, W = depth_map.height, depth_map.width
    device = depth_map.depth.device

    rays_o, rays_d = generate_rays(
        H, W, depth_map.focal_length, depth_map.camera_to_world
    )

    # Scale ray directions by depth
    flat_depth = depth_map.depth.reshape(-1)
    valid = flat_depth > 0
    points = rays_o[valid] + flat_depth[valid, None] * rays_d[valid]

    colors = None
    if depth_map.rgb is not None:
        flat_rgb = depth_map.rgb.reshape(-1, 3)
        colors = flat_rgb[valid]

    return PointCloud(points=points, colors=colors)


def merge_depth_maps(depth_maps: list[DepthMap]) -> PointCloud:
    """Merge multiple depth maps into a single point cloud.

    Back-projects each depth map and concatenates the results.

    Args:
        depth_maps: List of depth maps from different viewpoints.

    Returns:
        Merged point cloud.
    """
    all_points = []
    all_colors = []

    for dm in depth_maps:
        pc = depth_to_point_cloud(dm)
        all_points.append(pc.points)
        if pc.colors is not None:
            all_colors.append(pc.colors)

    points = torch.cat(all_points, dim=0)
    colors = torch.cat(all_colors, dim=0) if all_colors else None

    return PointCloud(points=points, colors=colors)


def compute_depth_edges(depth: torch.Tensor, threshold: float = 0.1) -> torch.Tensor:
    """Detect depth discontinuities (edges) using Sobel-like filtering.

    Useful for finding object boundaries in depth maps.

    Args:
        depth: Depth map, shape (H, W).
        threshold: Edge detection threshold.

    Returns:
        Binary edge map, shape (H, W).
    """
    # Sobel kernels
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)

    sobel_x = sobel_x.to(depth.device).reshape(1, 1, 3, 3)
    sobel_y = sobel_y.to(depth.device).reshape(1, 1, 3, 3)

    d = depth.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    gx = torch.nn.functional.conv2d(d, sobel_x, padding=1)
    gy = torch.nn.functional.conv2d(d, sobel_y, padding=1)

    magnitude = (gx.pow(2) + gy.pow(2)).sqrt().squeeze()
    return (magnitude > threshold).float()


if __name__ == "__main__":
    # Demo: create synthetic depth maps and process them
    H, W = 64, 64

    # Synthetic depth: sphere-like depth pattern
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
    )
    r = (x ** 2 + y ** 2).sqrt()
    depth = 3.0 + torch.where(r < 0.8, -torch.sqrt(0.64 - r.clamp(max=0.8) ** 2), torch.zeros_like(r))

    # Synthetic RGB
    rgb = torch.stack([0.5 + 0.5 * x, 0.5 + 0.5 * y, torch.ones_like(x) * 0.5], dim=-1)

    c2w = torch.eye(4)
    c2w[2, 3] = -4.0

    dm = DepthMap(depth=depth, rgb=rgb, camera_to_world=c2w, focal_length=50.0)

    print("Depth Map Processing Demo")
    print(f"  Depth shape: {dm.depth.shape}")
    print(f"  Depth range: [{dm.depth.min():.2f}, {dm.depth.max():.2f}]")

    norm_depth = normalize_depth(dm.depth)
    print(f"  Normalized range: [{norm_depth.min():.2f}, {norm_depth.max():.2f}]")

    colored = depth_to_colormap(norm_depth, colormap="turbo")
    print(f"  Colored depth shape: {colored.shape}")

    pc = depth_to_point_cloud(dm)
    print(f"  Back-projected point cloud: {pc.num_points} points")

    edges = compute_depth_edges(dm.depth, threshold=0.05)
    edge_pixels = edges.sum().item()
    print(f"  Depth edges: {int(edge_pixels)} edge pixels")
