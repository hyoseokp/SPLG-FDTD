"""Differentiable PyTorch implementation of the octant correction from train3d."""

import torch


def _mat(T):
    xx, yy, zz, xy, xz, yz = T.unbind(-1)
    return torch.stack(
        [torch.stack([xx, xy, xz], -1), torch.stack([xy, yy, yz], -1), torch.stack([xz, yz, zz], -1)], -2
    )


def lam_max3(A):
    """Largest eigenvalue of symmetric 3x3 matrices (closed form, trigonometric); finite gradients also for
    (near-)isotropic matrices, where it returns the mean of the diagonal."""
    q = (A[..., 0, 0] + A[..., 1, 1] + A[..., 2, 2]) / 3
    p1 = A[..., 0, 1] ** 2 + A[..., 0, 2] ** 2 + A[..., 1, 2] ** 2
    p2 = (A[..., 0, 0] - q) ** 2 + (A[..., 1, 1] - q) ** 2 + (A[..., 2, 2] - q) ** 2 + 2 * p1
    iso = p2 < 1e-14
    p = torch.sqrt(torch.where(iso, torch.ones_like(p2), p2) / 6)
    I = torch.eye(3, device=A.device, dtype=A.dtype)
    Bm = (A - q[..., None, None] * I) / p[..., None, None]
    r = (torch.linalg.det(Bm) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    lam = q + 2 * p * torch.cos(torch.acos(r) / 3)
    return torch.where(iso, q, lam)


def corrected(T, d):
    """Octant tensors T (..., 6) [xx, yy, zz, xy, xz, yz] corrected through their Cholesky factors by d (..., 6),
    scaled to lambda_max <= 1; d = 0 returns T."""
    M = _mat(T)
    L = torch.linalg.cholesky(M)
    dg = torch.exp(d[..., :3])
    L00, L11, L22 = L[..., 0, 0] * dg[..., 0], L[..., 1, 1] * dg[..., 1], L[..., 2, 2] * dg[..., 2]
    L10 = L[..., 1, 0] + 0.5 * d[..., 3] * L[..., 0, 0]
    L20 = L[..., 2, 0] + 0.5 * d[..., 4] * L[..., 0, 0]
    L21 = L[..., 2, 1] + 0.5 * d[..., 5] * L[..., 1, 1]
    z = torch.zeros_like(L00)
    Lc = torch.stack(
        [torch.stack([L00, z, z], -1), torch.stack([L10, L11, z], -1), torch.stack([L20, L21, L22], -1)], -2
    )
    A = Lc @ Lc.transpose(-1, -2)
    s = lam_max3(A).clamp(min=1.0)
    A = A / s[..., None, None]
    return torch.stack(
        [A[..., 0, 0], A[..., 1, 1], A[..., 2, 2], A[..., 0, 1], A[..., 0, 2], A[..., 1, 2]], -1
    )
