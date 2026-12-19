"""Random rotations for point cloud batches (replaces the pytorch3d dependency).

Modes:
    aligned : no rotation
    z       : random rotation about the Z axis (what the original VN code calls 'z')
    y       : random rotation about the Y axis = the vertical (up) axis in ShapeNetPart
    so3     : uniformly random 3D rotation
"""
import math

import torch


def random_rotation_matrices(n, mode, generator=None):
    """Return an (n, 3, 3) batch of rotation matrices, or None for 'aligned'."""
    if mode == 'aligned':
        return None
    if mode in ('z', 'y'):
        theta = torch.rand(n, generator=generator) * 2 * math.pi
        c, s = torch.cos(theta), torch.sin(theta)
        zero, one = torch.zeros(n), torch.ones(n)
        if mode == 'z':
            rows = [[c, -s, zero], [s, c, zero], [zero, zero, one]]
        else:
            rows = [[c, zero, s], [zero, one, zero], [-s, zero, c]]
        return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)
    if mode == 'so3':
        # A normalised Gaussian 4-vector is a uniformly random unit quaternion,
        # which gives a uniformly random rotation (same method as pytorch3d).
        q = torch.randn(n, 4, generator=generator)
        q = q / q.norm(dim=1, keepdim=True)
        w, x, y, z = q.unbind(1)
        R = torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ], dim=1).view(n, 3, 3)
        return R
    raise ValueError(f'unknown rotation mode: {mode}')


def rotate_batch(points, mode, generator=None):
    """Rotate a (B, N, 3) or (B, N, 6) batch. Normals (if present) are rotated too."""
    R = random_rotation_matrices(points.shape[0], mode, generator)
    if R is None:
        return points
    R = R.to(points.dtype)
    out = points.clone()
    out[..., 0:3] = points[..., 0:3] @ R.transpose(1, 2)
    if points.shape[-1] >= 6:
        out[..., 3:6] = points[..., 3:6] @ R.transpose(1, 2)
    return out
