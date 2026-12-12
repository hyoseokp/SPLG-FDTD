"""CUDA preparation used in both the L0 training scripts and the packaged model.

Keep the 3D grouped convolution for edge normals. Near a symmetry plane,
normalization can amplify a change in the summation order in FP32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torchfdtd.hodge.metrics import oct_diagonals

from . import ops


def smooth(rho):
    r = F.pad(rho[:, None], (0, 0, 0, 0, 3, 3), mode="replicate")[:, 0]
    z, y, x = [(torch.fft.fftfreq(n, device=r.device) * 2 * torch.pi).to(r.dtype) for n in r.shape[-3:]]
    filt = torch.exp(
        -0.5 * (z[:, None, None] ** 2 * 0.25 + (y[None, :, None] ** 2 + x[None, None, :] ** 2) * 0.25)
    )
    dims = (-3, -2, -1)
    return torch.fft.ifftn(torch.fft.fftn(r, dim=dims) * filt, dim=dims).real[:, 3:-3]


def octants(eps, P, *, smoothed=None):
    """Octant tensors (anisotropic subpixel smoothing) (B, P, 8, 6, N, N) of permittivity voxels eps (B, 3 (P - 1), ny, n) on the 60 nm grid."""
    if not eps.is_cuda or P != eps.shape[1] // 3 + 1:
        raise ValueError("CUDA dielectric preparation requires three fine voxels per cell")
    sm = smooth(eps) if smoothed is None else smoothed
    T = ops.classical(eps - 1, sm, P, 0, 2.0, 2.0, 1.0)[0]
    lo, hi = T[:, :1], T[:, -1:]  # octants beyond the end planes: continue the medium
    return torch.cat(
        [torch.cat([lo[:, :, :4], lo[:, :, :4]], 2), T[:, 1:-1], torch.cat([hi[:, :, 4:], hi[:, :, 4:]], 2)],
        1,
    )


def edge_kottke(eps, *, smoothed=None):
    """Inverse permittivity of every 60 nm edge from the cell centred on it (anisotropic subpixel smoothing, diagonal entry)."""
    sm = smooth(eps) if smoothed is None else smoothed
    sm = F.pad(sm[:, None], (0, 0, 0, 0, 1, 1), mode="replicate")[:, 0]
    c = sm[:, 1:-1]
    g = [
        0.5 * (c.roll(-1, 3) - c.roll(1, 3)),
        0.5 * (c.roll(-1, 2) - c.roll(1, 2)),
        0.5 * (sm[:, 2:] - sm[:, :-2]),
    ]
    f = torch.stack([eps, 1 / eps, *g], 1)
    f = F.pad(F.pad(f, (2, 2, 2, 2, 0, 0), mode="circular"), (0, 0, 0, 0, 2, 3), mode="replicate")
    al, ac = (
        eps.new_tensor([0.0, 0, 1, 1, 1]) / 3,
        eps.new_tensor([0.5, 1, 1, 0.5, 0]) / 3,
    )  # voxels -2..2 of node 3i
    out = []
    for c in range(3):
        w = [al if a == c else ac for a in range(3)]  # x, y, z weights
        k = (w[2][:, None, None] * w[1][None, :, None] * w[0][None, None, :])[None, None].expand(
            5, 1, 5, 5, 5
        )
        v = f if c < 2 else f[:, :, :-3]  # Ez: half planes only
        m = F.conv3d(v, k, stride=3, groups=5)
        nn = m[:, 2:].square().sum(1)
        n2 = torch.where(nn > 1e-20, m[:, 2 + c].square() / nn.clamp_min(1e-20), torch.zeros_like(nn))
        out.append(n2 * m[:, 1] + (1 - n2) / m[:, 0])
    return out


def classical(eps, P):
    """Octant tensors rescaled by a congruence (positive definite) so that the assembled diagonal of every edge is the
    smoothed value of its own cell: second order at interfaces on node planes, where the octants alone average 1 / eps."""
    smoothed = smooth(eps)
    T = octants(eps, P, smoothed=smoothed)
    edges = edge_kottke(eps, smoothed=smoothed)
    ax, ay, az = [(a / b).sqrt() for a, b in zip(edges, oct_diagonals(T))]
    X, Y = (ax, ax.roll(1, 3)), (ay, ay.roll(1, 2))
    Z = (torch.cat([az, az[:, -1:]], 1), torch.cat([az[:, :1], az], 1))
    A = torch.stack(
        [
            torch.stack(
                [
                    X[o & 1] ** 2,
                    Y[o >> 1 & 1] ** 2,
                    Z[o >> 2] ** 2,
                    X[o & 1] * Y[o >> 1 & 1],
                    X[o & 1] * Z[o >> 2],
                    Y[o >> 1 & 1] * Z[o >> 2],
                ],
                2,
            )
            for o in range(8)
        ],
        2,
    )
    T = (T * A).contiguous()
    return ops.corrected(T, torch.zeros_like(T))  # eigenvalues capped at vacuum
