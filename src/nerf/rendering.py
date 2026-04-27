"""Volume rendering for Neural Radiance Fields.

Implements the classical volume rendering equation that composites color
and density samples along each ray into a final pixel color and depth.

The discrete approximation:
    T_i = exp(-Σ_{j<i} σ_j δ_j)           (transmittance)
    w_i = T_i (1 - exp(-σ_i δ_i))          (alpha-compositing weight)
    C = Σ_i w_i c_i                         (rendered color)
    D = Σ_i w_i t_i                         (expected depth)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RenderOutput:
    """Output of volume rendering along a set of rays.

    Attributes:
        rgb: Rendered color per ray, shape (num_rays, 3).
        depth: Expected depth per ray, shape (num_rays,).
        weights: Per-sample compositing weights, shape (num_rays, num_samples).
        accumulation: Total accumulated opacity per ray, shape (num_rays,).
    """

    rgb: torch.Tensor
    depth: torch.Tensor
    weights: torch.Tensor
    accumulation: torch.Tensor


def volume_render(
    rgb: torch.Tensor,
    sigma: torch.Tensor,
    t_vals: torch.Tensor,
    white_background: bool = True,
) -> RenderOutput:
    """Render colors and depths from per-sample RGB and density values.

    Applies the discrete volume rendering equation to composite samples
    along each ray into final pixel colors and depth estimates.

    Args:
        rgb: Per-sample colors, shape (num_rays, num_samples, 3).
        sigma: Per-sample densities, shape (num_rays, num_samples, 1).
        t_vals: Sample distances along rays, shape (num_rays, num_samples).
        white_background: If True, composite over a white background.

    Returns:
        RenderOutput with rendered colors, depths, weights, and accumulation.
    """
    sigma = sigma.squeeze(-1)  # (N, S)

    # Compute distances between adjacent samples
    deltas = t_vals[:, 1:] - t_vals[:, :-1]  # (N, S-1)
    # Last delta is infinite (ray extends to infinity)
    deltas = torch.cat(
        [deltas, torch.full_like(deltas[:, :1], 1e10)], dim=-1
    )  # (N, S)

    # Alpha values: probability of hitting something in each interval
    alpha = 1.0 - torch.exp(-sigma * deltas)  # (N, S)

    # Transmittance: probability of reaching sample i without being absorbed
    # T_i = prod_{j<i} (1 - alpha_j)
    transmittance = torch.cumprod(
        torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=-1),
        dim=-1,
    )[:, :-1]  # (N, S)

    # Compositing weights
    weights = transmittance * alpha  # (N, S)

    # Rendered color
    rendered_rgb = (weights.unsqueeze(-1) * rgb).sum(dim=1)  # (N, 3)

    # Expected depth
    depth = (weights * t_vals).sum(dim=-1)  # (N,)

    # Accumulated opacity
    accumulation = weights.sum(dim=-1)  # (N,)

    if white_background:
        rendered_rgb = rendered_rgb + (1.0 - accumulation.unsqueeze(-1))

    return RenderOutput(
        rgb=rendered_rgb,
        depth=depth,
        weights=weights,
        accumulation=accumulation,
    )


def render_rays(
    model: torch.nn.Module,
    origins: torch.Tensor,
    directions: torch.Tensor,
    t_vals: torch.Tensor,
    points: torch.Tensor,
    white_background: bool = True,
) -> RenderOutput:
    """End-to-end rendering: query the NeRF model and composite.

    Args:
        model: NeRF MLP that takes (positions, directions) -> (rgb, sigma).
        origins: Ray origins, shape (num_rays, 3).
        directions: Ray directions, shape (num_rays, 3).
        t_vals: Sample distances, shape (num_rays, num_samples).
        points: 3D sample points, shape (num_rays, num_samples, 3).
        white_background: Composite over white if True.

    Returns:
        RenderOutput from volume rendering.
    """
    num_rays, num_samples, _ = points.shape

    # Flatten for batch MLP query
    flat_points = points.reshape(-1, 3)
    flat_dirs = directions[:, None, :].expand(-1, num_samples, -1).reshape(-1, 3)

    rgb_flat, sigma_flat = model(flat_points, flat_dirs)

    rgb_samples = rgb_flat.reshape(num_rays, num_samples, 3)
    sigma_samples = sigma_flat.reshape(num_rays, num_samples, 1)

    return volume_render(rgb_samples, sigma_samples, t_vals, white_background)


if __name__ == "__main__":
    # Demo: volume rendering with synthetic data
    num_rays, num_samples = 64, 32

    # Simulate a simple scene: density peak in the middle of each ray
    t_vals = torch.linspace(2.0, 6.0, num_samples).unsqueeze(0).expand(num_rays, -1)
    sigma = torch.zeros(num_rays, num_samples, 1)
    sigma[:, num_samples // 2 - 2 : num_samples // 2 + 2, :] = 5.0  # density peak

    rgb = torch.rand(num_rays, num_samples, 3)  # random colors

    output = volume_render(rgb, sigma, t_vals, white_background=True)
    print(f"Volume rendering demo:")
    print(f"  Rendered RGB shape: {output.rgb.shape}")
    print(f"  Depth shape: {output.depth.shape}")
    print(f"  Mean depth: {output.depth.mean():.2f}")
    print(f"  Mean accumulation: {output.accumulation.mean():.3f}")
    print(f"  Weight sum per ray: {output.weights.sum(dim=-1).mean():.3f}")
