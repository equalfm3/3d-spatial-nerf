"""Novel view rendering from a trained NeRF model.

Renders images from arbitrary camera viewpoints by generating rays,
querying the NeRF network, and compositing via volume rendering.
Supports batch rendering for efficiency and spiral camera paths
for smooth video generation.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import numpy as np

from ..nerf.model import NeRFConfig, NeRFMLP
from ..nerf.rays import generate_rays, stratified_sampling
from ..nerf.rendering import render_rays, RenderOutput
from ..spatial.transforms import spherical_poses, look_at


@dataclass
class RenderConfig:
    """Configuration for novel view rendering.

    Attributes:
        image_height: Output image height.
        image_width: Output image width.
        focal_length: Camera focal length.
        num_samples: Samples per ray.
        near: Near clipping distance.
        far: Far clipping distance.
        chunk_size: Number of rays to process at once (memory control).
        white_background: Whether to use a white background.
    """

    image_height: int = 100
    image_width: int = 100
    focal_length: float = 138.0
    num_samples: int = 64
    near: float = 2.0
    far: float = 6.0
    chunk_size: int = 4096
    white_background: bool = True


def render_image(
    model: NeRFMLP,
    camera_to_world: torch.Tensor,
    config: RenderConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a single image from a camera viewpoint.

    Generates rays for every pixel, queries the NeRF model in chunks,
    and assembles the final image.

    Args:
        model: Trained NeRF model.
        camera_to_world: 4x4 camera-to-world transformation.
        config: Rendering configuration.

    Returns:
        Tuple of (rgb_image, depth_map):
            rgb_image: shape (H, W, 3), values in [0, 1].
            depth_map: shape (H, W), depth values.
    """
    device = next(model.parameters()).device
    camera_to_world = camera_to_world.to(device)

    rays_o, rays_d = generate_rays(
        config.image_height, config.image_width, config.focal_length, camera_to_world
    )

    num_rays = rays_o.shape[0]
    all_rgb = []
    all_depth = []

    model.eval()
    with torch.no_grad():
        for i in range(0, num_rays, config.chunk_size):
            chunk_o = rays_o[i : i + config.chunk_size]
            chunk_d = rays_d[i : i + config.chunk_size]

            bundle = stratified_sampling(
                chunk_o, chunk_d, config.near, config.far,
                config.num_samples, perturb=False,
            )
            output = render_rays(
                model, chunk_o, chunk_d, bundle.t_vals, bundle.points,
                white_background=config.white_background,
            )
            all_rgb.append(output.rgb)
            all_depth.append(output.depth)

    rgb = torch.cat(all_rgb, dim=0).reshape(config.image_height, config.image_width, 3)
    depth = torch.cat(all_depth, dim=0).reshape(config.image_height, config.image_width)

    return rgb.clamp(0, 1), depth


def render_spiral(
    model: NeRFMLP,
    config: RenderConfig,
    num_views: int = 30,
    radius: float = 4.0,
    elevation: float = 30.0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Render a spiral sequence of novel views around the scene.

    Args:
        model: Trained NeRF model.
        config: Rendering configuration.
        num_views: Number of views in the spiral.
        radius: Camera orbit radius.
        elevation: Camera elevation angle in degrees.

    Returns:
        List of (rgb_image, depth_map) tuples.
    """
    poses = spherical_poses(num_views, radius=radius, elevation=elevation)
    results = []

    for i in range(num_views):
        rgb, depth = render_image(model, poses[i], config)
        results.append((rgb, depth))

    return results


def images_to_grid(
    images: list[torch.Tensor], ncols: int = 5, padding: int = 2
) -> torch.Tensor:
    """Arrange a list of images into a grid.

    Args:
        images: List of images, each shape (H, W, 3).
        ncols: Number of columns in the grid.
        padding: Pixels of padding between images.

    Returns:
        Grid image tensor, shape (grid_H, grid_W, 3).
    """
    n = len(images)
    nrows = math.ceil(n / ncols)
    H, W = images[0].shape[:2]

    grid_h = nrows * H + (nrows - 1) * padding
    grid_w = ncols * W + (ncols - 1) * padding
    grid = torch.ones(grid_h, grid_w, 3)

    for idx, img in enumerate(images):
        row, col = divmod(idx, ncols)
        y = row * (H + padding)
        x = col * (W + padding)
        grid[y : y + H, x : x + W] = img

    return grid


def main() -> None:
    """Entry point for novel view rendering."""
    parser = argparse.ArgumentParser(description="Render novel views from NeRF")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--num_views", type=int, default=8, help="Number of views to render")
    parser.add_argument("--output", type=str, default="renders", help="Output directory")
    args = parser.parse_args()

    # Create a small model for demo
    nerf_config = NeRFConfig(hidden_dim=64, num_layers=4, skip_layer=2)
    model = NeRFMLP(nerf_config)

    if args.checkpoint and Path(args.checkpoint).exists():
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"Loaded checkpoint from {args.checkpoint}")

    render_config = RenderConfig(image_height=32, image_width=32, focal_length=50.0)

    print(f"Rendering {args.num_views} novel views...")
    results = render_spiral(model, render_config, num_views=args.num_views, radius=4.0)

    images = [rgb for rgb, _ in results]
    grid = images_to_grid(images, ncols=4)
    print(f"Grid shape: {grid.shape}")
    print(f"Rendered {len(results)} views, image size: {results[0][0].shape}")

    # Depth statistics
    depths = [d for _, d in results]
    mean_depth = torch.stack(depths).mean().item()
    print(f"Mean depth across views: {mean_depth:.2f}")


if __name__ == "__main__":
    main()
