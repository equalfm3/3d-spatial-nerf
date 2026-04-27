"""3D bounding box detection from point clouds.

Estimates oriented 3D bounding boxes around objects in a point cloud.
Includes axis-aligned bounding box (AABB) computation, oriented bounding
box (OBB) via PCA, and a lightweight detection network that predicts
box parameters (center, size, rotation) from PointNet features.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pointnet import PointNetEncoder, PointNetConfig


@dataclass
class BoundingBox3D:
    """An oriented 3D bounding box.

    Attributes:
        center: Box center (x, y, z).
        size: Box dimensions (width, height, depth).
        rotation: 3x3 rotation matrix.
        label: Optional class label.
        score: Optional confidence score.
    """

    center: torch.Tensor
    size: torch.Tensor
    rotation: torch.Tensor
    label: int = -1
    score: float = 0.0

    @property
    def corners(self) -> torch.Tensor:
        """Compute the 8 corner points of the bounding box.

        Returns:
            Corner points, shape (8, 3).
        """
        dx, dy, dz = self.size[0] / 2, self.size[1] / 2, self.size[2] / 2
        offsets = torch.tensor(
            [
                [-dx, -dy, -dz], [dx, -dy, -dz], [dx, dy, -dz], [-dx, dy, -dz],
                [-dx, -dy, dz], [dx, -dy, dz], [dx, dy, dz], [-dx, dy, dz],
            ],
            device=self.center.device,
        )
        rotated = offsets @ self.rotation.T
        return rotated + self.center


def compute_aabb(points: torch.Tensor) -> BoundingBox3D:
    """Compute an axis-aligned bounding box for a set of points.

    Args:
        points: Input points, shape (N, 3).

    Returns:
        Axis-aligned BoundingBox3D.
    """
    min_pt = points.min(dim=0).values
    max_pt = points.max(dim=0).values
    center = (min_pt + max_pt) / 2
    size = max_pt - min_pt
    rotation = torch.eye(3, device=points.device)
    return BoundingBox3D(center=center, size=size, rotation=rotation)


def compute_obb(points: torch.Tensor) -> BoundingBox3D:
    """Compute an oriented bounding box using PCA.

    Finds the principal axes of the point distribution and computes
    the tightest box aligned to those axes.

    Args:
        points: Input points, shape (N, 3).

    Returns:
        Oriented BoundingBox3D.
    """
    centroid = points.mean(dim=0)
    centered = points - centroid

    # PCA via SVD
    _, _, Vt = torch.linalg.svd(centered, full_matrices=False)
    rotation = Vt  # rows are principal axes

    # Project points onto principal axes
    projected = centered @ rotation.T
    min_proj = projected.min(dim=0).values
    max_proj = projected.max(dim=0).values

    size = max_proj - min_proj
    center_local = (min_proj + max_proj) / 2
    center = center_local @ rotation + centroid

    return BoundingBox3D(center=center, size=size, rotation=rotation)


def box_iou_3d(box_a: BoundingBox3D, box_b: BoundingBox3D) -> float:
    """Compute approximate IoU between two axis-aligned 3D boxes.

    Uses axis-aligned approximation for simplicity. For oriented boxes,
    this gives a lower bound on the true IoU.

    Args:
        box_a: First bounding box.
        box_b: Second bounding box.

    Returns:
        Intersection over Union value in [0, 1].
    """
    a_min = box_a.center - box_a.size / 2
    a_max = box_a.center + box_a.size / 2
    b_min = box_b.center - box_b.size / 2
    b_max = box_b.center + box_b.size / 2

    inter_min = torch.maximum(a_min, b_min)
    inter_max = torch.minimum(a_max, b_max)
    inter_size = (inter_max - inter_min).clamp(min=0)
    inter_vol = inter_size.prod().item()

    vol_a = box_a.size.prod().item()
    vol_b = box_b.size.prod().item()
    union_vol = vol_a + vol_b - inter_vol

    return inter_vol / (union_vol + 1e-8)


class BoxDetectionHead(nn.Module):
    """Detection head that predicts 3D bounding box parameters.

    Takes global point cloud features from PointNet and regresses
    box center, size, and rotation (as a 6D continuous representation).

    Args:
        feature_dim: Input feature dimension from the encoder.
        num_classes: Number of object classes.
    """

    def __init__(self, feature_dim: int = 256, num_classes: int = 10) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.shared = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.center_head = nn.Linear(128, 3)
        self.size_head = nn.Linear(128, 3)
        self.rotation_head = nn.Linear(128, 6)  # 6D rotation representation
        self.class_head = nn.Linear(128, num_classes)
        self.score_head = nn.Linear(128, 1)

    def forward(
        self, features: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Predict bounding box parameters.

        Args:
            features: Global features, shape (batch, feature_dim).

        Returns:
            Dictionary with keys: center, size, rotation_6d, class_logits, scores.
        """
        h = self.shared(features)
        return {
            "center": self.center_head(h),
            "size": F.softplus(self.size_head(h)),  # positive sizes
            "rotation_6d": self.rotation_head(h),
            "class_logits": self.class_head(h),
            "scores": torch.sigmoid(self.score_head(h)),
        }


class PointCloudDetector(nn.Module):
    """End-to-end 3D object detector from point clouds.

    Combines a PointNet encoder with a box detection head.

    Args:
        num_classes: Number of object classes.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        config = PointNetConfig(
            num_classes=num_classes,
            feature_dims=(64, 128, 256),
            use_tnet=False,
        )
        self.encoder = PointNetEncoder(config)
        self.detection_head = BoxDetectionHead(
            feature_dim=self.encoder.global_feat_dim,
            num_classes=num_classes,
        )

    def forward(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        """Detect objects in a point cloud.

        Args:
            points: Input point cloud, shape (batch, num_points, 3).

        Returns:
            Detection predictions dictionary.
        """
        features, _ = self.encoder(points)
        return self.detection_head(features)


if __name__ == "__main__":
    from .processing import generate_sample_point_cloud

    # AABB and OBB demo
    pc = generate_sample_point_cloud(num_points=512, num_classes=2)
    aabb = compute_aabb(pc.points)
    obb = compute_obb(pc.points)

    print("3D Bounding Box Detection Demo")
    print(f"  AABB center: {aabb.center.tolist()}")
    print(f"  AABB size: {aabb.size.tolist()}")
    print(f"  OBB center: {obb.center.tolist()}")
    print(f"  OBB size: {obb.size.tolist()}")
    print(f"  AABB corners shape: {aabb.corners.shape}")

    iou = box_iou_3d(aabb, obb)
    print(f"  AABB-OBB IoU: {iou:.3f}")

    # Neural detector demo
    detector = PointCloudDetector(num_classes=4)
    batch = pc.points.unsqueeze(0).expand(4, -1, -1)
    preds = detector(batch)
    print(f"\nNeural detector output:")
    for key, val in preds.items():
        print(f"  {key}: {val.shape}")
    total_params = sum(p.numel() for p in detector.parameters())
    print(f"  Total parameters: {total_params:,}")
