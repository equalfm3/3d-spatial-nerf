"""3D spatial transformations.

Provides rotation matrices (Euler angles, axis-angle, quaternion),
homogeneous transformation composition, and camera pose utilities
used throughout the NeRF and point cloud pipelines.
"""

from __future__ import annotations

import math

import torch


def rotation_x(angle: float) -> torch.Tensor:
    """Rotation matrix around the X axis.

    Args:
        angle: Rotation angle in radians.

    Returns:
        3x3 rotation matrix.
    """
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float32)


def rotation_y(angle: float) -> torch.Tensor:
    """Rotation matrix around the Y axis.

    Args:
        angle: Rotation angle in radians.

    Returns:
        3x3 rotation matrix.
    """
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32)


def rotation_z(angle: float) -> torch.Tensor:
    """Rotation matrix around the Z axis.

    Args:
        angle: Rotation angle in radians.

    Returns:
        3x3 rotation matrix.
    """
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32)


def euler_to_rotation(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    """Convert Euler angles (ZYX convention) to a rotation matrix.

    Args:
        roll: Rotation around X axis in radians.
        pitch: Rotation around Y axis in radians.
        yaw: Rotation around Z axis in radians.

    Returns:
        3x3 rotation matrix.
    """
    return rotation_z(yaw) @ rotation_y(pitch) @ rotation_x(roll)


def axis_angle_to_rotation(axis: torch.Tensor, angle: float) -> torch.Tensor:
    """Convert axis-angle representation to a rotation matrix (Rodrigues).

    Args:
        axis: Unit rotation axis, shape (3,).
        angle: Rotation angle in radians.

    Returns:
        3x3 rotation matrix.
    """
    axis = axis / axis.norm().clamp(min=1e-8)
    K = torch.tensor(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
        dtype=torch.float32,
    )
    R = torch.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)
    return R


def quaternion_to_rotation(q: torch.Tensor) -> torch.Tensor:
    """Convert a unit quaternion to a rotation matrix.

    Args:
        q: Quaternion (w, x, y, z), shape (4,).

    Returns:
        3x3 rotation matrix.
    """
    q = q / q.norm().clamp(min=1e-8)
    w, x, y, z = q[0], q[1], q[2], q[3]
    return torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=torch.float32,
    )


def rotation_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Convert a rotation matrix to a unit quaternion.

    Uses Shepperd's method for numerical stability.

    Args:
        R: 3x3 rotation matrix.

    Returns:
        Quaternion (w, x, y, z), shape (4,).
    """
    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0].item() - R[1, 1].item() - R[2, 2].item())
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1].item() - R[0, 0].item() - R[2, 2].item())
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2].item() - R[0, 0].item() - R[1, 1].item())
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = torch.tensor([w, x, y, z], dtype=torch.float32)
    return q / q.norm()


def make_homogeneous(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Build a 4x4 homogeneous transformation matrix.

    Args:
        R: 3x3 rotation matrix.
        t: 3D translation vector, shape (3,).

    Returns:
        4x4 transformation matrix.
    """
    T = torch.eye(4, dtype=R.dtype)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def compose_transforms(T1: torch.Tensor, T2: torch.Tensor) -> torch.Tensor:
    """Compose two homogeneous transformations: T1 then T2.

    Args:
        T1: First 4x4 transformation.
        T2: Second 4x4 transformation.

    Returns:
        Combined 4x4 transformation T2 @ T1.
    """
    return T2 @ T1


def look_at(eye: torch.Tensor, target: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute a camera-to-world matrix using look-at convention.

    Args:
        eye: Camera position, shape (3,).
        target: Point the camera looks at, shape (3,).
        up: World up direction, shape (3,).

    Returns:
        4x4 camera-to-world transformation matrix.
    """
    forward = target - eye
    forward = forward / forward.norm().clamp(min=1e-8)
    right = torch.linalg.cross(forward, up)
    right = right / right.norm().clamp(min=1e-8)
    new_up = torch.linalg.cross(right, forward)

    c2w = torch.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = new_up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = eye
    return c2w


def spherical_poses(
    num_poses: int, radius: float = 4.0, elevation: float = 30.0
) -> torch.Tensor:
    """Generate camera poses on a sphere looking at the origin.

    Useful for rendering novel views around an object.

    Args:
        num_poses: Number of evenly-spaced poses.
        radius: Distance from origin.
        elevation: Elevation angle in degrees.

    Returns:
        Camera-to-world matrices, shape (num_poses, 4, 4).
    """
    phi = math.radians(elevation)
    poses = []
    for i in range(num_poses):
        theta = 2.0 * math.pi * i / num_poses
        x = radius * math.cos(theta) * math.cos(phi)
        y = radius * math.sin(phi)
        z = radius * math.sin(theta) * math.cos(phi)

        eye = torch.tensor([x, y, z])
        target = torch.zeros(3)
        up = torch.tensor([0.0, 1.0, 0.0])
        poses.append(look_at(eye, target, up))

    return torch.stack(poses)


if __name__ == "__main__":
    # Demo: various rotation representations
    R_euler = euler_to_rotation(0.1, 0.2, 0.3)
    print(f"Euler rotation (0.1, 0.2, 0.3):\n{R_euler}")

    axis = torch.tensor([0.0, 1.0, 0.0])
    R_aa = axis_angle_to_rotation(axis, math.pi / 4)
    print(f"\nAxis-angle (Y, 45°):\n{R_aa}")

    q = rotation_to_quaternion(R_euler)
    R_back = quaternion_to_rotation(q)
    print(f"\nQuaternion roundtrip error: {(R_euler - R_back).abs().max():.8f}")

    T = make_homogeneous(R_euler, torch.tensor([1.0, 2.0, 3.0]))
    print(f"\nHomogeneous transform:\n{T}")

    poses = spherical_poses(8, radius=3.0, elevation=30.0)
    print(f"\nSpherical poses: {poses.shape}")
    print(f"  Camera 0 position: {poses[0, :3, 3].tolist()}")
