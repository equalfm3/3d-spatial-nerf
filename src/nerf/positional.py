"""Positional encoding for NeRF inputs.

Maps low-dimensional coordinates (3D position, 2D direction) into a
higher-dimensional space using sinusoidal functions. This lets the MLP
learn high-frequency scene details that would otherwise be lost.

The encoding for a scalar x with L frequency bands is:
    γ(x) = [sin(2^0 πx), cos(2^0 πx), ..., sin(2^{L-1} πx), cos(2^{L-1} πx)]
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for NeRF.

    Encodes each input dimension independently using L frequency bands,
    producing 2*L features per input dimension. Optionally prepends the
    original input for a total of in_dim + 2*L*in_dim features.

    Args:
        in_dim: Dimensionality of the input (3 for position, 2 or 3 for direction).
        num_frequencies: Number of frequency bands L.
        include_input: Whether to concatenate the raw input to the encoding.
        log_sampling: If True, frequencies are spaced log-linearly; otherwise linearly.
    """

    def __init__(
        self,
        in_dim: int = 3,
        num_frequencies: int = 10,
        include_input: bool = True,
        log_sampling: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input

        if log_sampling:
            freq_bands = 2.0 ** torch.linspace(0.0, num_frequencies - 1, num_frequencies)
        else:
            freq_bands = torch.linspace(1.0, 2.0 ** (num_frequencies - 1), num_frequencies)

        # Register as buffer so it moves with the module but isn't a parameter
        self.register_buffer("freq_bands", freq_bands)

    @property
    def output_dim(self) -> int:
        """Total output dimensionality after encoding."""
        d = 2 * self.num_frequencies * self.in_dim
        if self.include_input:
            d += self.in_dim
        return d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply positional encoding.

        Args:
            x: Input tensor of shape (..., in_dim).

        Returns:
            Encoded tensor of shape (..., output_dim).
        """
        encoded = []
        if self.include_input:
            encoded.append(x)

        for freq in self.freq_bands:
            encoded.append(torch.sin(freq * math.pi * x))
            encoded.append(torch.cos(freq * math.pi * x))

        return torch.cat(encoded, dim=-1)


if __name__ == "__main__":
    # Demo: encode 3D positions and 3D directions
    pos_enc = PositionalEncoding(in_dim=3, num_frequencies=10)
    dir_enc = PositionalEncoding(in_dim=3, num_frequencies=4)

    positions = torch.randn(8, 3)
    directions = torch.randn(8, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)

    pos_encoded = pos_enc(positions)
    dir_encoded = dir_enc(directions)

    print(f"Position encoding: {positions.shape} -> {pos_encoded.shape}")
    print(f"  Output dim: {pos_enc.output_dim}")
    print(f"Direction encoding: {directions.shape} -> {dir_encoded.shape}")
    print(f"  Output dim: {dir_enc.output_dim}")
    print(f"Sample encoded position (first 10): {pos_encoded[0, :10].tolist()}")
