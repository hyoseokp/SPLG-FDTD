"""Lorentz pole strengths per edge and pole, and the cap that keeps the complete scheme stable.

With L = 4 / dt^2, F = max f_K, a0 = F lambda_C / L (the bound of the scheme without poles), m1 the l1 norm of the
coupling stencil M, and tau in (a0, 1):
  lam_o   = min(Gershgorin row bound, trace, 1) of every octant tensor            (>= lambda_max(T_o))
  d_e     = mean of lam_o over the 8 octant triplets of edge e + (F - 1) S_e^2     (K <= diag(d))
  c_e     = d_e tau F / (tau F - a0 d_e)
  r_e     = m1 sum_g |M_eg| c_g
  sigma_e = sum_q s_qe / (tau L - w_q^2)
  s_qe   <- s_qe / max(1, r_e sigma_e)
Then dt^2 lambda_max / 4 <= tau for the complete operator with poles, for any octant tensors with eigenvalues in
(0, 1] and any strengths s_qe >= 0. Absorbing layers are outside this statement."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torchfdtd.hodge import Lorentz
from torchfdtd.hodge.metrics import oct_diagonals
from torchfdtd.hodge.stencils import weights


def _shift(t, axis, s):
    """t (B, planes, NY, N) shifted by s cells: periodic in x and y, zero beyond the end planes in z."""
    if axis != 2:
        return t.roll(-s, -1 - axis)
    out = torch.zeros_like(t)
    if s > 0:
        out[:, :-s] = t[:, s:]
    else:
        out[:, -s:] = t[:, :s]
    return out


def _stencil(f, w, along):
    """25-point stencil with the 7 explicit weights w, for the component along axis `along`."""
    a, b = [ax for ax in range(3) if ax != along]
    out = w[0] * f
    for s1 in (-1, 1):
        out = out + w[1] * _shift(f, along, s1) + w[2] * _shift(f, along, 2 * s1)
        out = out + w[3] * (_shift(f, a, s1) + _shift(f, b, s1)) + w[4] * (_shift(f, a, 2 * s1) + _shift(f, b, 2 * s1))
        for s2 in (-1, 1):
            out = out + w[5] * (_shift(_shift(f, along, s1), a, s2) + _shift(_shift(f, along, s1), b, s2))
            out = out + w[6] * _shift(_shift(f, a, s1), b, s2)
    return out


class Cap:
    """Pole cap of one grid: coupling stencil m, pole frequencies w2 (grid units), the constants F, a0, m1, L and tau."""

    def __init__(self, m, w2, constants, tau):
        self.F, self.a0, self.m1, self.L = (constants[k] for k in ("F", "a0", "m1", "L"))
        self.tau = tau
        if not self.a0 < tau < 1 or any(v >= tau * self.L for v in w2):
            raise ValueError("The cap needs a0 < tau < 1 and pole frequencies below the time-step limit")
        self.mabs = [abs(v) for v in weights(tuple(m))]
        self.inv = torch.tensor([1.0 / (tau * self.L - v) for v in w2], dtype=torch.float64)

    def row_bound(self, T):
        """r_e of every edge: [x, y] on node planes and z on half planes, from the octants T (B, P, 8, 6, NY, N)."""
        xx, yy, zz, xy, xz, yz = T.unbind(3)
        lam = torch.maximum(torch.maximum(xx + xy.abs() + xz.abs(), yy + xy.abs() + yz.abs()), zz + xz.abs() + yz.abs())
        lam = torch.minimum(torch.minimum(lam, xx + yy + zz), torch.ones_like(lam))
        mean = oct_diagonals(torch.stack([lam] * 3, 3))
        d = [torch.clamp(a + (self.F - 1) * b, max=self.F) for a, b in zip(mean, oct_diagonals(T))]
        tF = self.tau * self.F
        return [self.m1 * _stencil(v * tF / (tF - self.a0 * v), self.mabs, ax) for ax, v in enumerate(d)]

    def apply(self, T, s):
        """Capped strengths, same layout as s: [x, y, z] of (B, Q, planes, NY, N)."""
        inv = self.inv.to(s[0].device, s[0].dtype).view(1, -1, 1, 1, 1)
        r = self.row_bound(T)
        return [v * (1.0 / torch.clamp(b[:, None] * (v * inv).sum(1, keepdim=True), min=1.0)) for b, v in zip(r, s)]


@dataclass(frozen=True)
class Strengths:
    """Strengths s_qe of lossless Lorentz poles with common frequencies, one per pole and edge.

    w2: omega_q**2 in h/c units. values: [x, y, z] of (B, Q, planes, ny, nx). m: coupling stencil."""

    w2: tuple[float, ...]
    values: tuple[torch.Tensor, ...]
    m: tuple[float, ...]

    def lorentz(self, tolerance=1e-4):
        """The same poles as one weight per edge shared by all poles, which is the form the engine steps.

        This exists when the dispersive voxels hold a single dispersive medium. Two dispersive media in one volume
        need one strength per pole and edge (code/general/pole_solver.py)."""
        with torch.no_grad():
            top = torch.stack([v.amax((0, 2, 3, 4)) for v in self.values]).amax(0)
        if not top.max() > 0:
            return None
        q = int(top.argmax())
        w = tuple(v[:, q] / top[q] for v in self.values)
        with torch.no_grad():
            keep = [i for i in range(len(self.w2)) if top[i] > 0]
            off = max(float((v[:, i] / top[i] - u).abs().max()) for v, u in zip(self.values, w) for i in keep)
        if off > tolerance:
            raise ValueError(
                "These pole strengths are not one weight per edge times one strength per pole: "
                "the volume holds more than one dispersive medium. Step the per-pole strengths instead."
            )
        return Lorentz(tuple((float(top[i]), self.w2[i]) for i in keep), w, self.m)
