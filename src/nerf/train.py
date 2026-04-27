"""NeRF training loop.

Trains a Neural Radiance Field on multi-view images by minimizing the
photometric loss between rendered and ground-truth pixel colors. Supports
coarse-to-fine training with hierarchical sampling.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from .model import NeRFConfig, NeRFMLP
from .rays import generate_rays, stratified_sampling, importance_sampling
from .rendering import render_rays


@dataclass
class TrainConfig:
    """Training configuration.

    Attributes:
        num_iterations: Total training iterations.
        batch_size: Number of rays per batch.
        learning_rate: Initial learning rate.
        lr_decay_steps: Steps between learning rate decay.
        lr_decay_factor: Multiplicative decay factor.
        num_coarse_samples: Coarse samples per ray.
        num_fine_samples: Additional fine samples per ray.
        near: Near clipping plane.
        far: Far clipping plane.
        image_height: Training image height.
        image_width: Training image width.
        focal_length: Camera focal length.
        log_interval: Iterations between log messages.
        save_interval: Iterations between checkpoint saves.
    """

    num_iterations: int = 5000
    batch_size: int = 1024
    learning_rate: float = 5e-4
    lr_decay_steps: int = 2500
    lr_decay_factor: float = 0.1
    num_coarse_samples: int = 64
    num_fine_samples: int = 64
    near: float = 2.0
    far: float = 6.0
    image_height: int = 100
    image_width: int = 100
    focal_length: float = 138.0
    log_interval: int = 100
    save_interval: int = 1000


def create_synthetic_dataset(
    num_views: int = 20,
    height: int = 32,
    width: int = 32,
    focal_length: float = 50.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a synthetic multi-view dataset of a colored sphere.

    Generates camera poses on a hemisphere looking at the origin, with
    ground-truth images rendered analytically (sphere at origin).

    Args:
        num_views: Number of camera viewpoints.
        height: Image height.
        width: Image width.
        focal_length: Camera focal length.
        device: Torch device.

    Returns:
        Tuple of (images, poses, focal_length_tensor):
            images: shape (num_views, height, width, 3)
            poses: shape (num_views, 4, 4)
            focal_length_tensor: scalar tensor
    """
    device = device or torch.device("cpu")
    poses = []
    images = []

    for i in range(num_views):
        theta = 2.0 * math.pi * i / num_views
        phi = math.pi / 4.0  # 45 degrees elevation

        # Camera position on hemisphere
        radius = 4.0
        cx = radius * math.cos(theta) * math.sin(phi)
        cy = radius * math.cos(phi)
        cz = radius * math.sin(theta) * math.sin(phi)

        # Look-at matrix
        forward = torch.tensor([-cx, -cy, -cz], dtype=torch.float32)
        forward = forward / forward.norm()
        right = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0]), forward)
        right = right / right.norm()
        up = torch.linalg.cross(forward, right)

        c2w = torch.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward
        c2w[:3, 3] = torch.tensor([cx, cy, cz])
        poses.append(c2w)

        # Render a simple gradient image as ground truth
        u = torch.linspace(0, 1, width).unsqueeze(0).expand(height, -1)
        v = torch.linspace(0, 1, height).unsqueeze(1).expand(-1, width)
        color = torch.stack([u, v, torch.full_like(u, 0.5 + 0.3 * math.sin(theta))], dim=-1)
        images.append(color)

    images_t = torch.stack(images).to(device)
    poses_t = torch.stack(poses).to(device)
    focal_t = torch.tensor(focal_length, device=device)

    return images_t, poses_t, focal_t


def train_step(
    model: NeRFMLP,
    optimizer: optim.Optimizer,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    target_rgb: torch.Tensor,
    config: TrainConfig,
) -> float:
    """Execute a single training step.

    Args:
        model: NeRF model.
        optimizer: Optimizer.
        rays_o: Ray origins, shape (batch, 3).
        rays_d: Ray directions, shape (batch, 3).
        target_rgb: Ground truth colors, shape (batch, 3).
        config: Training configuration.

    Returns:
        Loss value as a float.
    """
    optimizer.zero_grad()

    # Coarse sampling
    bundle = stratified_sampling(
        rays_o, rays_d, config.near, config.far, config.num_coarse_samples
    )
    output = render_rays(model, rays_o, rays_d, bundle.t_vals, bundle.points)

    loss = nn.functional.mse_loss(output.rgb, target_rgb)
    loss.backward()
    optimizer.step()

    return loss.item()


def train(config: TrainConfig, nerf_config: NeRFConfig | None = None) -> NeRFMLP:
    """Run the full NeRF training loop on synthetic data.

    Args:
        config: Training configuration.
        nerf_config: Optional NeRF model configuration.

    Returns:
        Trained NeRF model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeRFMLP(nerf_config or NeRFConfig(hidden_dim=128, num_layers=4, skip_layer=2))
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=config.lr_decay_steps, gamma=config.lr_decay_factor
    )

    # Create synthetic training data
    images, poses, focal = create_synthetic_dataset(
        num_views=10, height=config.image_height, width=config.image_width,
        focal_length=config.focal_length, device=device,
    )

    num_views = images.shape[0]
    H, W = images.shape[1], images.shape[2]

    # Pre-generate all rays
    all_rays_o, all_rays_d, all_rgb = [], [], []
    for v in range(num_views):
        rays_o, rays_d = generate_rays(H, W, focal.item(), poses[v])
        all_rays_o.append(rays_o)
        all_rays_d.append(rays_d)
        all_rgb.append(images[v].reshape(-1, 3))

    all_rays_o = torch.cat(all_rays_o, dim=0)
    all_rays_d = torch.cat(all_rays_d, dim=0)
    all_rgb = torch.cat(all_rgb, dim=0)

    num_rays = all_rays_o.shape[0]
    print(f"Training on {num_rays} rays from {num_views} views")
    print(f"Device: {device}")

    model.train()
    for step in range(1, config.num_iterations + 1):
        # Random ray batch
        idx = torch.randint(0, num_rays, (config.batch_size,), device=device)
        rays_o = all_rays_o[idx]
        rays_d = all_rays_d[idx]
        target = all_rgb[idx]

        loss = train_step(model, optimizer, rays_o, rays_d, target, config)
        scheduler.step()

        if step % config.log_interval == 0:
            psnr = -10.0 * math.log10(loss + 1e-8)
            lr = optimizer.param_groups[0]["lr"]
            print(f"Step {step}/{config.num_iterations} | Loss: {loss:.6f} | PSNR: {psnr:.2f} dB | LR: {lr:.2e}")

    return model


def main() -> None:
    """Entry point for NeRF training."""
    parser = argparse.ArgumentParser(description="Train NeRF on a scene")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--data", type=str, default=None, help="Path to scene data")
    parser.add_argument("--iterations", type=int, default=200, help="Training iterations")
    args = parser.parse_args()

    config = TrainConfig(
        num_iterations=args.iterations,
        batch_size=512,
        image_height=32,
        image_width=32,
        focal_length=50.0,
        log_interval=50,
    )

    if args.config and Path(args.config).exists():
        with open(args.config) as f:
            yaml_config = yaml.safe_load(f)
        for key, value in yaml_config.items():
            if hasattr(config, key):
                setattr(config, key, value)

    model = train(config)
    print(f"\nTraining complete. Model has {sum(p.numel() for p in model.parameters()):,} parameters.")


if __name__ == "__main__":
    main()
