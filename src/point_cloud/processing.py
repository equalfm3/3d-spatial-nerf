"""Point cloud processing utilities.

Provides core operations for 3D point clouds: loading, normalization,
downsampling (farthest point sampling and voxel grid), nearest-neighbor
search, and normal estimation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class PointCloud:
    """A 3D point cloud with optional attributes.

    Attributes:
        points: Nx3 array of 3D coordinates.
        colors: Optional Nx3 array of RGB colors in [0, 1].
        normals: Optional Nx3 array of surface normals.
        labels: Optional N array of integer class labels.
    """

    points: torch.Tensor
    colors: torch.Tensor | None = None
    normals: torch.Tensor | None = None
    labels: torch.Tensor | None = None

    @property
    def num_points(self) -> int:
        """Number of points in the cloud."""
        return self.points.shape[0]

    def to(self, device: torch.device) -> PointCloud:
        """Move all tensors to the given device."""
        return PointCloud(
            points=self.points.to(device),
            colors=self.colors.to(device) if self.colors is not None else None,
            normals=self.normals.to(device) if self.normals is not None else None,
            labels=self.labels.to(device) if self.labels is not None else None,
        )


def normalize_point_cloud(pc: PointCloud) -> PointCloud:
    """Center and scale a point cloud to fit in the unit sphere.

    Subtracts the centroid and divides by the maximum distance from center.

    Args:
        pc: Input point cloud.

    Returns:
        Normalized point cloud.
    """
    centroid = pc.points.mean(dim=0, keepdim=True)
    centered = pc.points - centroid
    max_dist = centered.norm(dim=-1).max()
    normalized = centered / (max_dist + 1e-8)
    return PointCloud(
        points=normalized, colors=pc.colors, normals=pc.normals, labels=pc.labels
    )


def farthest_point_sampling(points: torch.Tensor, num_samples: int) -> torch.Tensor:
    """Downsample a point cloud using farthest point sampling (FPS).

    Iteratively selects the point farthest from the already-selected set,
    producing a well-distributed subset.

    Args:
        points: Input points, shape (N, 3).
        num_samples: Number of points to select.

    Returns:
        Indices of selected points, shape (num_samples,).
    """
    N = points.shape[0]
    device = points.device
    num_samples = min(num_samples, N)

    indices = torch.zeros(num_samples, dtype=torch.long, device=device)
    distances = torch.full((N,), float("inf"), device=device)

    # Start from a random point
    current = torch.randint(0, N, (1,), device=device).item()
    indices[0] = current

    for i in range(1, num_samples):
        dist_to_current = (points - points[current].unsqueeze(0)).pow(2).sum(dim=-1)
        distances = torch.minimum(distances, dist_to_current)
        current = distances.argmax().item()
        indices[i] = current

    return indices


def voxel_downsample(
    pc: PointCloud, voxel_size: float = 0.05
) -> PointCloud:
    """Downsample a point cloud using a voxel grid.

    Groups points into voxels and replaces each group with its centroid.

    Args:
        pc: Input point cloud.
        voxel_size: Side length of each voxel.

    Returns:
        Downsampled point cloud.
    """
    # Quantize to voxel grid
    voxel_indices = torch.floor(pc.points / voxel_size).long()

    # Hash voxel indices to unique keys
    mins = voxel_indices.min(dim=0).values
    voxel_indices = voxel_indices - mins
    maxs = voxel_indices.max(dim=0).values + 1
    keys = (
        voxel_indices[:, 0] * maxs[1] * maxs[2]
        + voxel_indices[:, 1] * maxs[2]
        + voxel_indices[:, 2]
    )

    unique_keys, inverse = torch.unique(keys, return_inverse=True)
    num_voxels = unique_keys.shape[0]

    # Average points per voxel
    new_points = torch.zeros(num_voxels, 3, device=pc.points.device)
    counts = torch.zeros(num_voxels, device=pc.points.device)
    new_points.scatter_add_(0, inverse.unsqueeze(1).expand(-1, 3), pc.points)
    counts.scatter_add_(0, inverse, torch.ones(pc.num_points, device=pc.points.device))
    new_points = new_points / counts.unsqueeze(1).clamp(min=1)

    new_colors = None
    if pc.colors is not None:
        new_colors = torch.zeros(num_voxels, 3, device=pc.points.device)
        new_colors.scatter_add_(0, inverse.unsqueeze(1).expand(-1, 3), pc.colors)
        new_colors = new_colors / counts.unsqueeze(1).clamp(min=1)

    return PointCloud(points=new_points, colors=new_colors)


def estimate_normals(points: torch.Tensor, k: int = 20) -> torch.Tensor:
    """Estimate surface normals using PCA on k-nearest neighbors.

    For each point, finds k nearest neighbors, computes the covariance
    matrix, and takes the eigenvector with the smallest eigenvalue.

    Args:
        points: Input points, shape (N, 3).
        k: Number of neighbors for normal estimation.

    Returns:
        Estimated normals, shape (N, 3).
    """
    N = points.shape[0]
    k = min(k, N)

    # Pairwise distances
    dists = torch.cdist(points, points)  # (N, N)
    _, knn_idx = dists.topk(k, dim=-1, largest=False)  # (N, k)

    neighbors = points[knn_idx]  # (N, k, 3)
    centered = neighbors - neighbors.mean(dim=1, keepdim=True)

    # Covariance matrix per point
    cov = torch.bmm(centered.transpose(1, 2), centered) / k  # (N, 3, 3)

    # Smallest eigenvector = normal direction
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    normals = eigenvectors[:, :, 0]  # smallest eigenvalue
    normals = normals / normals.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    return normals


def generate_sample_point_cloud(
    num_points: int = 2048, num_classes: int = 4
) -> PointCloud:
    """Generate a synthetic point cloud with labeled clusters.

    Creates clusters of points around random centers, useful for testing
    classification and segmentation pipelines.

    Args:
        num_points: Total number of points.
        num_classes: Number of clusters/classes.

    Returns:
        Labeled point cloud.
    """
    points_per_class = num_points // num_classes
    all_points, all_labels, all_colors = [], [], []

    class_colors = torch.rand(num_classes, 3)

    for c in range(num_classes):
        center = torch.randn(3) * 2.0
        pts = center + torch.randn(points_per_class, 3) * 0.3
        all_points.append(pts)
        all_labels.append(torch.full((points_per_class,), c, dtype=torch.long))
        all_colors.append(class_colors[c].unsqueeze(0).expand(points_per_class, -1))

    return PointCloud(
        points=torch.cat(all_points),
        colors=torch.cat(all_colors),
        labels=torch.cat(all_labels),
    )


if __name__ == "__main__":
    pc = generate_sample_point_cloud(num_points=1024, num_classes=4)
    print(f"Generated point cloud: {pc.num_points} points")

    pc_norm = normalize_point_cloud(pc)
    print(f"Normalized range: [{pc_norm.points.min():.3f}, {pc_norm.points.max():.3f}]")

    fps_idx = farthest_point_sampling(pc.points, 256)
    print(f"FPS downsampled: {fps_idx.shape[0]} points")

    pc_voxel = voxel_downsample(pc, voxel_size=0.5)
    print(f"Voxel downsampled: {pc_voxel.num_points} points")

    normals = estimate_normals(pc.points[:100], k=10)
    print(f"Estimated normals shape: {normals.shape}")
    print(f"Normal magnitudes (should be ~1): {normals.norm(dim=-1).mean():.4f}")
