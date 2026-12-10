"""Waveguide devices along z: full-vector guided modes of a cross-section, mode source and modal amplitudes of the exit field.

The modes are computed on the 20 nm Yee cross-section (sparse eigenproblem for the transverse E at each wavelength) and sampled at the
Ex, Ey positions of every solver grid, so the coarse and the reference grids see the same physical source and the same projection.
Amplitudes are those of unit-power modes, divided by the amplitude that the same source launches through the straight input guide."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import torch

import common as cm
import solver as sv


def modes(eps2, lam_nm, count=2, dx=20.0, n_guess=None):
    """Guided modes of eps2 (ny, nx) on dx cells: list of dict(neff, e (2, ny, nx) [Ex, Ey], h (2, ny, nx) [Hy, -Hx]), power
    sum(e . h) dx^2 = 1 (lossless, real fields). Derivatives in units of k0."""
    ny, nx = eps2.shape
    e = np.asarray(eps2, float)
    av = lambda a, ax: 0.5 * (a + np.roll(a, 1, ax))
    ex, ey, ez = av(e, 0), av(e, 1), av(av(e, 0), 1)                      # tangential averages at Ex, Ey, Ez
    k = 2 * np.pi / lam_nm
    D = lambda n: sp.diags([-np.ones(n), np.ones(n - 1)], [0, 1]) / (dx * k)
    Ux, Uy = sp.kron(sp.eye(ny), D(nx)).tocsr(), sp.kron(D(ny), sp.eye(nx)).tocsr()
    Vx, Vy = -Ux.T, -Uy.T
    iz = sp.diags(1 / ez.ravel())
    I = sp.eye(nx * ny)
    Q = sp.bmat([[I + Ux @ iz @ Vx, Ux @ iz @ Vy], [Uy @ iz @ Vx, I + Uy @ iz @ Vy]])          # neff e = Q h
    R = sp.bmat([[sp.diags(ex.ravel()) + Vy @ Uy, -Vy @ Ux], [-Vx @ Uy, sp.diags(ey.ravel()) + Vx @ Ux]])   # neff h = R e
    s = (n_guess or 0.98 * np.sqrt(e.max())) ** 2
    w, v = sla.eigs((Q @ R).tocsc(), k=count + 2, sigma=s)
    out = []
    for i in np.argsort(-w.real):
        n = np.sqrt(w[i].real)
        if abs(w[i].imag) > 1e-6 or n ** 2 < e[0, 0] * 1.0005 or len(out) == count:
            continue
        f = v[:, i] / v[np.argmax(np.abs(v[:, i])), i]
        f = f.real
        h = R @ f / n
        p = np.sqrt(np.sum(f * h) * dx ** 2)
        out.append(dict(neff=float(n), e=(f / p).reshape(2, ny, nx), h=(h / p).reshape(2, ny, nx)))
    return out


def sample(f, dx):
    """(2, n, n) field at the Ex, Ey positions of the 20 nm grid -> positions of the dx grid (linear interpolation)."""
    n = f.shape[-1]
    m = n * 20 // dx
    out = []
    for c, (ox, oy) in enumerate(((.5, 0.), (0., .5))):
        px, py = ((np.arange(m) + ox) * dx / 20 - ox) % n, ((np.arange(m) + oy) * dx / 20 - oy) % n
        ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
        fx, fy = (px - ix)[None, :], (py - iy)[:, None]
        g = lambda j, i: f[c][np.ix_(j % n, i % n)]
        out.append((1 - fy) * ((1 - fx) * g(iy, ix) + fx * g(iy, ix + 1)) + fy * ((1 - fx) * g(iy + 1, ix) + fx * g(iy + 1, ix + 1)))
    return np.stack(out)


class Port:
    """Modes of a cross-section at the wavelengths of common: source profile (centre wavelength) and projection."""

    def __init__(self, eps2, count=1):
        lam = np.array(cm.LAMBDAS_NM)
        eps2 = np.asarray(eps2)
        ref = modes(eps2, lam[len(lam) // 2], count)
        self.ref, self.count = ref, len(ref)
        self.m = []
        for l in lam:                                                       # the same mode order and sign at every wavelength
            c = modes(eps2, l, count + 2)
            row = []
            for r in ref:
                ov = [np.sum(q["e"] * r["h"]) * 400 for q in c]
                j = int(np.argmax(np.abs(ov)))
                row.append(dict(neff=c[j]["neff"], e=c[j]["e"] * np.sign(ov[j]), h=c[j]["h"] * np.sign(ov[j])))
            self.m.append(row)

    def neff(self):
        return np.array([[q["neff"] for q in r] for r in self.m])

    def source(self, s, mode=0):
        p = torch.tensor(sample(self.ref[mode]["e"], s.dx), device=s.dev, dtype=s.dtype)
        return (p / p.abs().max())[None]

    def amplitudes(self, s, E):
        """(B, F, modes) amplitudes of the forward exit field E (B, F, 2, N, N)."""
        if getattr(self, "_h", (None,))[0] != s.dx:
            h = np.stack([[sample(q["h"], s.dx) for q in r] for r in self.m])     # (F, modes, 2, N, N)
            self._h = (s.dx, torch.tensor(h * s.dx ** 2, device=s.dev, dtype=E.real.dtype))
        return torch.einsum("bfcyx,fmcyx->bfm", E, self._h[1].to(E.dtype))


def solve(s, eps, prof, net=None):
    """Exit field of voxels eps (Z, n, n) on solver s: learned (net) or classical 60 nm tensors, or a reference grid."""
    if s.dx != 60:
        return s.run_reference(eps, prof)
    e = eps[None].to(s.dev, s.dtype)
    T = sv.classical(e, s.g.nz + 1)
    return s.run(T if net is None else net(e, T), prof)
