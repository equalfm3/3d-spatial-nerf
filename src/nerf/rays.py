"""Ray generation and hierarchical sampling for NeRF.

Generates camera rays from pixel coordinates and intrinsic/extrinsic matrices,
then samples points along each ray for volume rendering. Supports both
stratified (coarse) and importance (fine) sampling strategies.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RayBundle:
    """A bundle of rays with sampled points along them.

    Attributes:
        origins: Ray origin points, shape (num_rays, 3).
        directions: Unit ray directions, shape (num_rays, 3).
        t_vals: Distances along rays where points are sampled, shape (num_rays, num_samples).
        points: 3D sample points, shape (num_rays, num_samples, 3).
    """

    origins: torch.Tensor
    directions: torch.Tensor
    t_vals: torch.Tensor
    points: torch.Tensor


def generate_rays(
    height: int,
    width: int,
    focal_length: float,
    camera_to_world: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate camera rays for every pixel in an image.

    Computes ray origins and directions in world space from camera intrinsics
    (pinhole model) and an extrinsic camera-to-world transformation matrix.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        focal_length: Camera focal length in pixels.
        camera_to_world: 4x4 camera-to-world transformation matrix.

    Returns:
        Tuple of (origins, directions), each shape (height * width, 3).
    """
    device = camera_to_world.device

    # Pixel grid — center of each pixel
    i, j = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )

    # Camera-space directions (OpenGL convention: -z forward)
    dirs_cam = torch.stack(
        [
            (j - width * 0.5) / focal_length,
            -(i - height * 0.5) / focal_length,
            -torch.ones_like(i),
        ],
        dim=-1,
    )  # (H, W, 3)

    # Rotate to world space
    rotation = camera_to_world[:3, :3]  # (3, 3)
    dirs_world = (dirs_cam[..., None, :] @ rotation.T).squeeze(-2)  # (H, W, 3)
    dirs_world = dirs_world / dirs_world.norm(dim=-1, keepdim=True)

    # Origin is the camera position (translation column)
    origins = camera_to_world[:3, 3].expand_as(dirs_world)

    return origins.reshape(-1, 3), dirs_world.reshape(-1, 3)


def stratified_sampling(
    origins: torch.Tensor,
    directions: torch.Tensor,
    near: float,
    far: float,
    num_samples: int,
    perturb: bool = True,
) -> RayBundle:
    """Sample points along rays using stratified (uniform + jitter) sampling.

    Divides [near, far] into num_samples equal bins and draws one random
    sample per bin (during training) or uses bin centers (during inference).

    Args:
        origins: Ray origins, shape (num_rays, 3).
        directions: Ray directions, shape (num_rays, 3).
        near: Near clipping distance.
        far: Far clipping distance.
        num_samples: Number of samples per ray.
        perturb: If True, add uniform noise within each bin.

    Returns:
        RayBundle with sampled points.
    """
    num_rays = origins.shape[0]
    device = origins.device

    t_vals = torch.linspace(near, far, num_samples, device=device)
    t_vals = t_vals.unsqueeze(0).expand(num_rays, -1)  # (N, S)

    if perturb:
        bin_size = (far - near) / num_samples
        noise = torch.rand_like(t_vals) * bin_size
        t_vals = t_vals + noise

    # Compute 3D sample points: o + t*d
    points = origins[:, None, :] + t_vals[:, :, None] * directions[:, None, :]

    return RayBundle(origins=origins, directions=directions, t_vals=t_vals, points=points)


def importance_sampling(
    origins: torch.Tensor,
    directions: torch.Tensor,
    t_vals: torch.Tensor,
    weights: torch.Tensor,
    num_importance: int,
) -> RayBundle:
    """Resample points along rays weighted by coarse density estimates.

    Uses inverse CDF sampling to concentrate fine samples in regions
    where the coarse network predicted high density.

    Args:
        origins: Ray origins, shape (num_rays, 3).
        directions: Ray directions, shape (num_rays, 3).
        t_vals: Coarse sample distances, shape (num_rays, num_coarse).
        weights: Coarse rendering weights, shape (num_rays, num_coarse).
        num_importance: Number of additional importance samples.

    Returns:
        RayBundle with combined coarse + importance samples, sorted by distance.
    """
    device = origins.device

    # Build PDF from weights (add small epsilon for stability)
    weights = weights + 1e-5
    pdf = weights / weights.sum(dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)

    # Inverse CDF sampling
    u = torch.rand(origins.shape[0], num_importance, device=device)
    u = u.contiguous()

    indices = torch.searchsorted(cdf, u, right=True)
    below = (indices - 1).clamp(min=0)
    above = indices.clamp(max=cdf.shape[-1] - 1)

    cdf_below = torch.gather(cdf, 1, below)
    cdf_above = torch.gather(cdf, 1, above)
    t_below = torch.gather(t_vals, 1, below.clamp(max=t_vals.shape[-1] - 1))
    t_above = torch.gather(t_vals, 1, above.clamp(max=t_vals.shape[-1] - 1))

    denom = cdf_above - cdf_below
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t_importance = t_below + (u - cdf_below) / denom * (t_above - t_below)

    # Merge and sort
    t_combined, _ = torch.sort(torch.cat([t_vals, t_importance], dim=-1), dim=-1)
    points = origins[:, None, :] + t_combined[:, :, None] * directions[:, None, :]

    return RayBundle(origins=origins, directions=directions, t_vals=t_combined, points=points)


if __name__ == "__main__":
    # Demo: generate rays for a small image
    c2w = torch.eye(4)
    c2w[2, 3] = -3.0  # camera at z=-3

    origins, directions = generate_rays(height=32, width=32, focal_length=50.0, camera_to_world=c2w)
    print(f"Generated {origins.shape[0]} rays")
    print(f"  Origin sample: {origins[0].tolist()}")
    print(f"  Direction sample: {directions[0].tolist()}")

    bundle = stratified_sampling(origins[:16], directions[:16], near=1.0, far=6.0, num_samples=64)
    print(f"\nStratified sampling:")
    print(f"  Points shape: {bundle.points.shape}")
    print(f"  t range: [{bundle.t_vals.min():.2f}, {bundle.t_vals.max():.2f}]")

    fake_weights = torch.rand(16, 64)
    fine_bundle = importance_sampling(
        origins[:16], directions[:16], bundle.t_vals, fake_weights, num_importance=64
    )
    print(f"\nImportance sampling (coarse + fine):")
    print(f"  Points shape: {fine_bundle.points.shape}")
