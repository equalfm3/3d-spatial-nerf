"""PointNet classifier for 3D point cloud classification.

Implements the PointNet architecture: per-point MLPs, a symmetric max-pool
aggregation to achieve permutation invariance, and a classification head.
Optionally includes the T-Net for input and feature alignment.

Reference: Qi et al., "PointNet: Deep Learning on Point Sets for 3D
Classification and Segmentation", CVPR 2017.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .processing import generate_sample_point_cloud, normalize_point_cloud


@dataclass
class PointNetConfig:
    """Configuration for PointNet.

    Attributes:
        num_classes: Number of output classes.
        input_dim: Input point dimensionality (3 for xyz).
        use_tnet: Whether to use T-Net for input alignment.
        feature_dims: Hidden dimensions for per-point feature extraction.
        classifier_dims: Hidden dimensions for the classification head.
        dropout: Dropout probability in the classifier.
    """

    num_classes: int = 10
    input_dim: int = 3
    use_tnet: bool = True
    feature_dims: tuple[int, ...] = (64, 128, 256)
    classifier_dims: tuple[int, ...] = (256, 128)
    dropout: float = 0.3


class TNet(nn.Module):
    """Transformation Network (T-Net) for spatial alignment.

    Predicts a k×k transformation matrix from the input point cloud,
    initialized close to identity. Ensures the network is invariant
    to certain geometric transformations.

    Args:
        k: Dimensionality of the transformation (3 for input, 64 for features).
    """

    def __init__(self, k: int = 3) -> None:
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)

        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, k * k)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(128)

        # Initialize to identity
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.fc2.bias.data.copy_(torch.eye(k).flatten())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict transformation matrix.

        Args:
            x: Point features, shape (batch, k, num_points).

        Returns:
            Transformation matrix, shape (batch, k, k).
        """
        B = x.shape[0]
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))

        h = h.max(dim=-1).values  # (B, 256)
        h = F.relu(self.bn4(self.fc1(h)))
        transform = self.fc2(h).view(B, self.k, self.k)
        return transform


class PointNetEncoder(nn.Module):
    """PointNet feature encoder with optional T-Net alignment.

    Extracts per-point features through shared MLPs (implemented as 1D
    convolutions), then aggregates to a global feature via max pooling.

    Args:
        config: PointNet configuration.
    """

    def __init__(self, config: PointNetConfig) -> None:
        super().__init__()
        self.use_tnet = config.use_tnet

        if config.use_tnet:
            self.input_tnet = TNet(k=config.input_dim)

        # Build shared MLP layers
        dims = [config.input_dim] + list(config.feature_dims)
        convs = []
        bns = []
        for i in range(len(dims) - 1):
            convs.append(nn.Conv1d(dims[i], dims[i + 1], 1))
            bns.append(nn.BatchNorm1d(dims[i + 1]))
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        self.global_feat_dim = config.feature_dims[-1]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Extract global point cloud features.

        Args:
            x: Point cloud, shape (batch, num_points, input_dim).

        Returns:
            Tuple of (global_features, transform_matrix):
                global_features: shape (batch, global_feat_dim).
                transform_matrix: shape (batch, k, k) or None.
        """
        x = x.transpose(1, 2)  # (B, D, N)
        transform = None

        if self.use_tnet:
            transform = self.input_tnet(x)
            x = torch.bmm(transform, x)

        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x)))

        # Symmetric aggregation: max pool over points
        global_feat = x.max(dim=-1).values  # (B, C)
        return global_feat, transform


class PointNetClassifier(nn.Module):
    """PointNet classification network.

    Combines the PointNet encoder with a classification MLP head.

    Args:
        config: PointNet configuration.
    """

    def __init__(self, config: PointNetConfig | None = None) -> None:
        super().__init__()
        config = config or PointNetConfig()
        self.config = config
        self.encoder = PointNetEncoder(config)

        # Classification head
        dims = [self.encoder.global_feat_dim] + list(config.classifier_dims) + [config.num_classes]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(config.dropout))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Classify a point cloud.

        Args:
            x: Point cloud, shape (batch, num_points, 3).

        Returns:
            Tuple of (logits, transform):
                logits: Class logits, shape (batch, num_classes).
                transform: T-Net matrix or None.
        """
        global_feat, transform = self.encoder(x)
        logits = self.classifier(global_feat)
        return logits, transform


def tnet_regularization(transform: torch.Tensor) -> torch.Tensor:
    """Regularization loss encouraging T-Net output to be orthogonal.

    Args:
        transform: Predicted transformation, shape (batch, k, k).

    Returns:
        Scalar regularization loss.
    """
    k = transform.shape[1]
    eye = torch.eye(k, device=transform.device).unsqueeze(0)
    diff = torch.bmm(transform, transform.transpose(1, 2)) - eye
    return diff.pow(2).sum() / transform.shape[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PointNet classification demo")
    parser.add_argument("--data", type=str, default=None, help="Path to point cloud data")
    args = parser.parse_args()

    config = PointNetConfig(num_classes=4, feature_dims=(64, 128, 256))
    model = PointNetClassifier(config)

    # Generate synthetic data
    pc = generate_sample_point_cloud(num_points=1024, num_classes=4)
    pc = normalize_point_cloud(pc)

    # Create a batch
    batch = pc.points.unsqueeze(0).expand(8, -1, -1)
    labels = pc.labels[:8]  # dummy labels

    logits, transform = model(batch)
    preds = logits.argmax(dim=-1)

    print(f"PointNet classifier:")
    print(f"  Input: {batch.shape}")
    print(f"  Logits: {logits.shape}")
    print(f"  Predictions: {preds.tolist()}")
    if transform is not None:
        reg_loss = tnet_regularization(transform)
        print(f"  T-Net regularization loss: {reg_loss.item():.6f}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
