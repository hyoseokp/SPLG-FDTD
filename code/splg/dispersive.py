"""One correction network for lossless dielectrics with and without Lorentz dispersion.

Every medium is eps(w) = eps_inf + sum_q s_q / (w_q^2 - w^2) with pole frequencies w_q shared by all media and its
own eps_inf >= 1 and strengths s_q >= 0. A nondispersive medium has s_q = 0. A voxel that mixes two media is linear
in eps(w), hence in eps_inf and s_q.

- Input per 20 nm voxel: log eps_inf and log eps at 450, 650 and 1300 nm. Equal channels mean no dispersion. Input per
  node: the 48 classical octant entries of eps_inf.
- Output per node: 48 Cholesky corrections of the octant tensors (ops.corrected: SPD and the vacuum cap) and 24
  octant-axis log-scales of the pole strengths. The scale of an edge is the mean of exp(tanh(d)) over the 8 octant
  triplets that contain it and is shared by its poles. Both vanish identically in homogeneous media.
- The network is not equivariant by construction. It was trained with random frames of the cube group.
- poles.Cap bounds the scaled strengths afterwards, which makes the complete scheme stable for every output."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchfdtd.hodge.metrics import oct_diagonals

from . import ops
from .cholesky import _mat
from .dielectric import smooth

IN_LAMS = (450.0, 650.0, 1300.0)  # nm, permittivities fed to the network besides eps_inf
LAM_REF = 600.0  # nm, linearization wavelength of the classical tensors
C_IN = 1 + len(IN_LAMS)


def chi(lam_nm, w2, dt, dx_nm=60.0):
    """(len(lam), Q) pole shapes 1 / (w_q^2 - Wd^2) of the leapfrog poles, Wd = (2 / dt) sin(w dt / 2), grid units."""
    w = 2 * np.pi * dx_nm / np.atleast_1d(np.asarray(lam_nm, dtype=np.float64))
    return 1.0 / (np.asarray(w2, dtype=np.float64)[None, :] - ((2 / dt * np.sin(w * dt / 2)) ** 2)[:, None])


def channels(eps_inf, s, xs):
    """Network channels (B, 4, Z, NY, N) of voxel fields eps_inf (B, Z, NY, N), s (B, Q, Z, NY, N); xs: chi(IN_LAMS)."""
    return torch.cat([eps_inf[:, None], eps_inf[:, None] + torch.einsum("lq,bqzyx->blzyx", xs, s)], 1).log()


def _octant_means(a, o):
    """Means over octant o of the nodes, weights 2/3 and 1/3 from the node outwards, of block voxels
    a (..., 3 NS, 3 NY, 3 N): periodic laterally, octants above nodes 0 .. NS - 1 or below nodes 1 .. NS."""
    for dim, low in ((-1, o & 1), (-2, o >> 1 & 1)):
        a = (2 * a.roll(1, dim) + a.roll(2, dim)) / 3 if low else (2 * a + a.roll(-1, dim)) / 3
        a = a.index_select(dim, torch.arange(0, a.shape[dim], 3, device=a.device))
    return (2 * (a[..., 2::3, :, :] if o >> 2 else a[..., 0::3, :, :]) + a[..., 1::3, :, :]) / 3


def _octant_tensors(fields, Q, xr):
    """Inverse eps_inf tensors (B, NS, 8, 6, N, N) and pole slope diagonals (B, Q, 3, 8, NS, N, N) of every octant from
    the block fields (B, 5 + 2 Q, 3 NS, 3 NY, 3 N) = [e, 1 / e, gx, gy, gz, s_q, s_q / e^2] at LAM_REF."""
    Ts, Bs = [], []
    for o in range(8):
        m = _octant_means(fields, o)
        ea, ia, gx, gy, gz = m[:, :5].unbind(1)
        sa, qa = m[:, 5 : 5 + Q], m[:, 5 + Q :]
        norm = (gx * gx + gy * gy + gz * gz).clamp_min(1e-24).sqrt()
        nv = [torch.where(norm > 1e-9, v / norm, torch.zeros_like(v)) for v in (gx, gy, gz)]
        E6, B6 = [], []
        for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            P, I = nv[a] * nv[b], float(a == b)
            Bq = sa * (I - P)[:, None] + (qa / ia[:, None] ** 2) * P[:, None]
            E6.append(ea * (I - P) + (1.0 / ia) * P - (Bq * xr.view(1, -1, 1, 1, 1)).sum(1))
            if a == b:
                B6.append(Bq)
        K = torch.linalg.inv(_mat(torch.stack(E6, -1)))
        Ts.append(torch.stack([K[..., 0, 0], K[..., 1, 1], K[..., 2, 2], K[..., 0, 1], K[..., 0, 2], K[..., 1, 2]], 2))
        Bs.append(torch.stack(B6, 2))
    return torch.stack(Ts, 2), torch.stack(Bs, 3)


def classical(eps_inf, s, xr, slab=None, chunk=16):
    """Octant tensors T (B, P, 8, 6, NY, N) of eps_inf and edge strengths [x, y, z] (B, Q, planes, NY, N) of every pole
    on the 60 nm grid, from the voxels eps_inf (B, 3 (P - 1), 3 NY, 3 N) and s (B, Q, ...) of the whole domain:
    anisotropic subpixel smoothing of every octant at LAM_REF, linearized in the pole contributions. xr: chi(LAM_REF).

    slab = (z0, z1): voxels of the patterned layer. Interface normals are then taken from this layer alone, as in
    training. The voxels outside must form laterally uniform, nondispersive layers. Without it the normals come from
    the whole volume, and the octants beyond the end planes continue the medium."""
    B, Z, NY, N = eps_inf.shape
    P, Q = Z // 3 + 1, s.shape[1]
    z0, z1 = (0, Z) if slab is None else slab
    if not (0 <= z0 < z1 <= Z) or z0 % 3 or z1 % 3:
        raise ValueError("slab must be a voxel range on node planes, in multiples of three")
    outside = torch.cat([eps_inf[:, :z0], eps_inf[:, z1:]], 1)
    if (outside != outside[..., :1, :1]).any() or s[:, :, :z0].any() or s[:, :, z1:].any():
        raise ValueError("Outside the slab the volume must consist of uniform, nondispersive layers")
    e, sw = eps_inf[:, z0:z1], s[:, :, z0:z1]
    eref = e + (sw * xr.view(1, -1, 1, 1, 1)).sum(1)
    sm = smooth(eref)
    gz = torch.cat([sm[:, :1], sm, sm[:, -1:]], 1)
    grad = [0.5 * (sm.roll(-1, d) - sm.roll(1, d)) for d in (-1, -2)] + [0.5 * (gz[:, 2:] - gz[:, :-2])]
    fields = torch.cat([torch.stack([eref, 1 / eref, *grad], 1), sw, sw / eref[:, None] ** 2], 1)
    k0, NS = z0 // 3, (z1 - z0) // 3
    Ts, Bs = [], []
    for c in range(0, NS, chunk):  # node-plane chunks, recomputed in the backward pass
        f = fields[:, :, 3 * c : 3 * (c + chunk)]
        if torch.is_grad_enabled() and f.requires_grad:
            t, b = checkpoint(_octant_tensors, f, Q, xr, use_reentrant=False)
        else:
            t, b = _octant_tensors(f, Q, xr)
        Ts.append(t), Bs.append(b)
    Tb, Bb = torch.cat(Ts, 1), torch.cat(Bs, 4)
    # Uniform layers outside the slab: isotropic octants above and below every node plane.
    layer = eps_inf[:, :, 0, 0]
    up, dn = (1 / torch.cat(v, 1) for v in ((layer[:, 0::3], layer[:, -1:]), (layer[:, :1], layer[:, 2::3])))
    T = eps_inf.new_zeros(B, P, 8, 6, NY // 3, N // 3)
    T[:, :, :4, :3] = up.view(B, P, 1, 1, 1, 1)
    T[:, :, 4:, :3] = dn.view(B, P, 1, 1, 1, 1)
    lo = T[:, k0 : k0 + 1, 4:] if k0 else Tb[:, :1, :4]
    hi = T[:, k0 + NS : k0 + NS + 1, :4] if k0 + NS < P - 1 else Tb[:, -1:, 4:]
    T = torch.cat(
        [
            T[:, :k0],
            torch.cat([Tb[:, :1, :4], lo], 2),
            torch.cat([Tb[:, 1:, :4], Tb[:, :-1, 4:]], 2),
            torch.cat([hi, Tb[:, -1:, 4:]], 2),
            T[:, k0 + NS + 1 :],
        ],
        1,
    )
    if not Q:
        return T, None
    # Edge strength of a pole: mean slope diagonal over the 8 octant triplets of the edge.
    slopes = Bb.reshape(B * Q, 3, 8, NS, NY // 3, N // 3).permute(0, 3, 2, 1, 4, 5)
    full = slopes.new_zeros(B * Q, NS + 1, 8, 3, NY // 3, N // 3)
    full[:, :NS, :4] = slopes[:, :, :4]
    full[:, 1:, 4:] = slopes[:, :, 4:]
    W = [F.pad(w, (0, 0, 0, 0, k0, P - (c == 2) - k0 - w.shape[1])) for c, w in enumerate(oct_diagonals(full))]
    return T, [w.reshape(B, Q, *w.shape[1:]) for w in W]


class Closure(nn.Module):
    def __init__(self, width=64, depth=4):
        super().__init__()
        self.depth = depth
        self.inp = nn.Conv3d(64 * C_IN + 48, width, 1)
        self.body = nn.ModuleList([nn.Conv3d(width, width, 3) for _ in range(depth)])
        self.head = nn.Conv3d(width, 48 + 24, 1, bias=False)
        nn.init.zeros_(self.head.weight)

    def _layer(self, conv, h):
        return F.gelu(conv(h)) + h[..., 1:-1, 1:-1, 1:-1]

    def net(self, le, T):
        """le (B, 4, 3 (n - 1) + 4 per axis) voxel channels, T (B, z, 8, 6, y, x) on n nodes per axis -> raw outputs
        (B, z - 2 D, 8, 9, y - 2 D, x - 2 D): six tensor corrections and three pole log-scales per octant."""
        w, D = self.inp.weight, self.depth
        B, sh = T.shape[0], (T.shape[1], T.shape[4], T.shape[5])
        wv = w[:, : 64 * C_IN].reshape(-1, C_IN, 4, 4, 4)
        h = F.conv3d(le, wv, stride=3)
        t = T.permute(0, 2, 3, 1, 4, 5).reshape(B, 48, *sh)
        h = F.gelu(h + F.conv3d(t, w[:, 64 * C_IN :], self.inp.bias))
        ck = torch.is_grad_enabled() and h.numel() > 2**27
        for c in self.body:
            h = checkpoint(self._layer, c, h, use_reentrant=False) if ck else self._layer(c, h)
        # The same network on the homogeneous medium of the node's mean channels, every convolution summed.
        c = slice(3 * D, -3 * D)
        m = F.avg_pool3d(le[:, :, c, c, c], 4, 3)
        iso = torch.tensor([1.0, 1, 1, 0, 0, 0], device=le.device, dtype=le.dtype).repeat(8)
        g = torch.einsum("wc,bczyx->bwzyx", wv.flatten(2).sum(2), m)
        g = g + (w[:, 64 * C_IN :].flatten(1) @ iso)[None, :, None, None, None] * torch.exp(-m[:, :1])
        g = F.gelu(g + self.inp.bias[None, :, None, None, None])
        for v in self.body:
            g = F.gelu(F.conv3d(g, v.weight.sum((2, 3, 4), keepdim=True), v.bias)) + g
        d = self.head(h - g)
        return d.reshape(B, 8, 9, *d.shape[2:]).permute(0, 3, 1, 2, 4, 5)

    def forward(self, vol, T):
        """vol (B, 4, 3 (P - 1), 3 NY, 3 N) voxel channels of the whole grid, T (B, P, 8, 6, NY, N) classical.
        Returns the corrected tensors (B, P, 8, 6, NY, N) and the edge scales [x, y, z] (B, planes, NY, N)."""
        D = self.depth
        le = F.pad(vol, (3 * D + 2, 3 * D - 1) * 2 + (0, 0), mode="circular")
        le = F.pad(le, (0, 0, 0, 0, 3 * D + 2, 3 * D + 2), mode="replicate")
        B, P, _, _, NY, N = T.shape
        t = F.pad(T.permute(0, 2, 3, 1, 4, 5).reshape(B, 48, P, NY, N), (D, D, D, D, 0, 0), mode="circular")
        t = F.pad(t, (0, 0, 0, 0, D, D), mode="replicate")
        t = t.reshape(B, 8, 6, P + 2 * D, NY + 2 * D, N + 2 * D).permute(0, 3, 1, 2, 4, 5)
        d = self.net(le, t)
        Tn = ops.corrected(T.contiguous(), d[:, :, :, :6].contiguous())
        return Tn, list(oct_diagonals(torch.exp(torch.tanh(d[:, :, :, 6:]))))
