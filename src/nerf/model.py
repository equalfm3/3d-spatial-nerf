"""NeRF MLP architecture.

Implements the core neural radiance field network: an MLP that maps a 3D
position and viewing direction to an RGB color and volume density (sigma).
Uses a skip connection at the midpoint, following the original NeRF paper.

Architecture:
    Position encoding -> 8-layer MLP (with skip at layer 4) -> density σ
    Concat direction encoding -> 1-layer MLP -> RGB color
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .positional import PositionalEncoding


@dataclass
class NeRFConfig:
    """Configuration for the NeRF MLP.

    Attributes:
        pos_frequencies: Number of positional encoding frequencies for xyz.
        dir_frequencies: Number of positional encoding frequencies for direction.
        hidden_dim: Width of hidden layers.
        num_layers: Number of layers before the density head.
        skip_layer: Layer index where the skip connection is applied.
    """

    pos_frequencies: int = 10
    dir_frequencies: int = 4
    hidden_dim: int = 256
    num_layers: int = 8
    skip_layer: int = 4


class NeRFMLP(nn.Module):
    """Neural Radiance Field MLP.

    Takes positionally-encoded 3D coordinates and viewing directions,
    outputs RGB color and volume density for each query point.

    Args:
        config: NeRF model configuration.
    """

    def __init__(self, config: NeRFConfig | None = None) -> None:
        super().__init__()
        config = config or NeRFConfig()
        self.config = config

        self.pos_encoder = PositionalEncoding(in_dim=3, num_frequencies=config.pos_frequencies)
        self.dir_encoder = PositionalEncoding(in_dim=3, num_frequencies=config.dir_frequencies)

        pos_dim = self.pos_encoder.output_dim
        dir_dim = self.dir_encoder.output_dim

        # Build position MLP layers
        layers: list[nn.Module] = [nn.Linear(pos_dim, config.hidden_dim), nn.ReLU(inplace=True)]
        for i in range(1, config.num_layers):
            in_features = config.hidden_dim
            if i == config.skip_layer:
                in_features += pos_dim  # skip connection
            layers.append(nn.Linear(in_features, config.hidden_dim))
            layers.append(nn.ReLU(inplace=True))

        self.pos_layers = nn.ModuleList(
            [layers[i] for i in range(0, len(layers), 2)]  # Linear layers only
        )
        self.skip_layer = config.skip_layer

        # Density head (no activation — ReLU applied during rendering)
        self.sigma_head = nn.Linear(config.hidden_dim, 1)

        # Color branch: combine features with direction encoding
        self.feature_linear = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.color_layers = nn.Sequential(
            nn.Linear(config.hidden_dim + dir_dim, config.hidden_dim // 2),
            nn.ReLU(inplace=True),
        )
        self.rgb_head = nn.Linear(config.hidden_dim // 2, 3)

    def forward(
        self, positions: torch.Tensor, directions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict color and density for query points.

        Args:
            positions: 3D coordinates, shape (..., 3).
            directions: Viewing directions (unit vectors), shape (..., 3).

        Returns:
            Tuple of (rgb, sigma):
                rgb: Predicted color in [0, 1], shape (..., 3).
                sigma: Volume density (non-negative), shape (..., 1).
        """
        pos_enc = self.pos_encoder(positions)
        dir_enc = self.dir_encoder(directions)

        # Position MLP with skip connection
        h = pos_enc
        for i, layer in enumerate(self.pos_layers):
            if i == self.skip_layer:
                h = torch.cat([h, pos_enc], dim=-1)
            h = F.relu(layer(h), inplace=True)

        # Density output
        sigma = F.relu(self.sigma_head(h))

        # Color output conditioned on direction
        features = self.feature_linear(h)
        h_color = torch.cat([features, dir_enc], dim=-1)
        h_color = self.color_layers(h_color)
        rgb = torch.sigmoid(self.rgb_head(h_color))

        return rgb, sigma


if __name__ == "__main__":
    config = NeRFConfig(hidden_dim=128, num_layers=4, skip_layer=2)
    model = NeRFMLP(config)

    batch_size = 1024
    positions = torch.randn(batch_size, 3)
    directions = torch.randn(batch_size, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)

    rgb, sigma = model(positions, directions)
    print(f"NeRF MLP output shapes:")
    print(f"  RGB: {rgb.shape}, range [{rgb.min():.3f}, {rgb.max():.3f}]")
    print(f"  Sigma: {sigma.shape}, range [{sigma.min():.3f}, {sigma.max():.3f}]")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
