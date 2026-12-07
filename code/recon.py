"""Maxwell-constrained reconstruction of fine (20 nm) fields from coarse (60 nm) fields, frequency domain.

Skeleton: a fine edge on a face of coarse cell (I, J, K) takes the bilinear interpolation, across the face,
of the four coarse edges of its component in that cell (constant along the edge direction), so shared faces
get identical values from both cells and the de Rham restriction (mean of three collinear fine edges)
returns every coarse value exactly.
Interior: the fine edges inside each coarse cell solve the fine discrete Maxwell equations
    (C^T C - w~^2 diag(eps)) E = 0,   w~ = (2/dt) sin(w dt/2)   (fine units: cell = 1, c = 1),
exactly, with the skeleton as Dirichlet data (batched 36 x 36 solves for r = 3). Faraday's law then holds on
every fine face by construction (H = C E / (i w~)) and Ampere's law on every interior fine edge.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

R = 3   # coarse / fine ratio


def cube_edges(r=R):
    """Fine edges of an r^3 cube as (axis, i, j, k); the coordinate along axis is the edge index (centre +1/2)."""
    edges = []
    for ax in range(3):
        rng = [range(r + 1)] * 3
        rng[ax] = range(r)
        edges += [(ax, *p) for p in itertools.product(*rng)]     # p = (i, j, k) in x, y, z
    return edges


def local_operator(r=R):
    """C^T C over all fine faces of the cube, and the interior / skeleton edge index sets."""
    edges = cube_edges(r)
    idx = {e: n for n, e in enumerate(edges)}
    rows = []
    for ax in range(3):                                          # face with normal ax
        a, b = (ax + 1) % 3, (ax + 2) % 3
        rng = [range(r)] * 3
        rng[ax] = range(r + 1)
        for p in itertools.product(*rng):
            row = np.zeros(len(edges))
            def e(axis, other, off):
                q = list(p)
                q[other] += off
                return idx[(axis, *q)]
            row[e(a, b, 0)] += 1
            row[e(b, a, 1)] += 1
            row[e(a, b, 1)] -= 1
            row[e(b, a, 0)] -= 1
            rows.append(row)
    C = np.array(rows)
    interior = [n for n, (ax, *p) in enumerate(edges) if all(0 < p[d] < r for d in range(3) if d != ax)]
    skeleton = [n for n in range(len(edges)) if n not in set(interior)]
    return edges, C.T @ C, np.array(interior), np.array(skeleton)


def interp_matrix(r=R):
    """W (nE, 12): fine cube edge values from the 12 coarse edges ordered (axis, t1, t2) with t in {0, 1} for
    the two transverse axes in increasing axis order; bilinear across, constant along."""
    edges = cube_edges(r)
    W = np.zeros((len(edges), 12))
    for n, (ax, *p) in enumerate(edges):
        d1, d2 = [d for d in range(3) if d != ax]
        u, v = p[d1] / r, p[d2] / r
        for t1, t2 in itertools.product((0, 1), (0, 1)):
            W[n, ax * 4 + t1 * 2 + t2] = (u if t1 else 1 - u) * (v if t2 else 1 - v)
    return W


def coarse_corners(Ec):
    """Ec = (Ex, Ey, Ez) coarse complex (..., Z, Y, X) on node planes (Ex, Ey) / half planes (Ez), periodic x, y.
    Returns (..., Kc, Y, X, 12) for coarse cells K = 0..Kc-1 between node planes K and K+1."""
    Ex, Ey, Ez = Ec
    Kc = Ez.shape[-3]
    sx = lambda a: torch.roll(a, -1, -1)
    sy = lambda a: torch.roll(a, -1, -2)
    zl = lambda a: a[..., :Kc, :, :]
    zh = lambda a: a[..., 1:Kc + 1, :, :]
    cols = []
    for t1, t2 in itertools.product((0, 1), (0, 1)):              # Ex: transverse (y, z)
        a = Ex if t1 == 0 else sy(Ex)
        cols.append(zl(a) if t2 == 0 else zh(a))
    for t1, t2 in itertools.product((0, 1), (0, 1)):              # Ey: transverse (x, z)
        a = Ey if t1 == 0 else sx(Ey)
        cols.append(zl(a) if t2 == 0 else zh(a))
    for t1, t2 in itertools.product((0, 1), (0, 1)):              # Ez: transverse (x, y)
        a = Ez if t1 == 0 else sx(Ez)
        cols.append(a if t2 == 0 else sy(a))
    return torch.stack(cols, -1)


def fine_cubes(Ef, Kc, k0=0, r=R):
    """Gather fine edge values (..., Kc, Y, X, nE) of coarse cells (fine node planes r*K + k0 ...)."""
    Ex, Ey, Ez = Ef
    n = Ex.shape[-1]
    Y = n // r
    out = []
    for ax, i, j, k in cube_edges(r):
        A = (Ex, Ey, Ez)[ax]
        zs = torch.arange(Kc, device=A.device) * r + k + k0
        ys = (torch.arange(Y, device=A.device) * r + j) % n
        xs = (torch.arange(Y, device=A.device) * r + i) % n
        out.append(A[..., zs, :, :][..., :, ys, :][..., :, :, xs])
    return torch.stack(out, -1)


def restrict(Ef, Kc, k0=0, r=R):
    """De Rham restriction: coarse edge = mean of its r collinear fine edges (Ex, Ey on node planes,
    Ez on half planes). Returns coarse (Ex, Ey, Ez) with Kc+1 node planes and Kc half planes."""
    Ex, Ey, Ez = Ef
    n = Ex.shape[-1]
    Y = n // r
    zs_n = torch.arange(Kc + 1, device=Ex.device) * r + k0
    cx = sum(Ex[..., zs_n, :, :][..., ::r, :][..., :, i::r][..., :Y, :Y] for i in range(r)) / r
    cy = sum(Ey[..., zs_n, :, :][..., j::r, :][..., :, ::r][..., :Y, :Y] for j in range(r)) / r
    cz = sum(Ez[..., torch.arange(Kc, device=Ex.device) * r + k0 + k, :, :][..., ::r, ::r] for k in range(r)) / r
    return cx, cy, cz


class Reconstructor:
    def __init__(self, omega_tilde, device, dtype=torch.complex128):
        _, CtC, interior, skeleton = local_operator()
        self.I = torch.as_tensor(interior, device=device)
        self.S = torch.as_tensor(skeleton, device=device)
        self.CtC = torch.as_tensor(CtC, device=device, dtype=dtype)
        self.W = torch.as_tensor(interp_matrix(), device=device, dtype=dtype)
        self.w2 = torch.as_tensor(np.asarray(omega_tilde) ** 2, device=device, dtype=dtype)   # (F,)

    def apply(self, E, eps_cube):
        """A E without forming A: (C^T C) E - w~^2 eps E.  E (..., F, nE), eps_cube (..., nE)."""
        return E @ self.CtC.T - self.w2[:, None] * eps_cube[..., None, :].to(E.dtype) * E

    def interpolate(self, corners):
        """corners (..., F, 12) -> fine cube values (..., F, nE) (bilinear, no Maxwell solve)."""
        return corners @ self.W.T

    def solve(self, corners, eps_cube, chunk=4096):
        """corners (..., F, 12), eps_cube (..., nE) -> fine cube field (..., F, nE) with exact interior Maxwell."""
        E = self.interpolate(corners)
        I, S = self.I, self.S
        lead = E.shape[:-2]
        Ef = E.reshape(-1, *E.shape[-2:])
        ef = eps_cube.reshape(-1, eps_cube.shape[-1]).to(E.dtype)
        CII = self.CtC[I[:, None], I[None, :]]
        CIS = self.CtC[I[:, None], S[None, :]]
        out = Ef.clone()
        for a in range(0, Ef.shape[0], chunk):
            b = slice(a, a + chunk)
            A = CII - self.w2[:, None, None] * torch.diag_embed(ef[b][:, I])[:, None]       # (c, F, nI, nI)
            rhs = -(Ef[b][..., S] @ CIS.T)                                                   # (c, F, nI)
            out[b][..., I] = torch.linalg.solve(A, rhs[..., None])[..., 0]
        return out.reshape(*lead, *E.shape[-2:])

    def residual(self, E, eps_cube):
        """A E restricted to interior edges (..., F, nI)."""
        return self.apply(E, eps_cube)[..., self.I]


# ---------------------------------------------------------------- level 2: overlapping Schwarz on faces
def box_edges(nx, ny, nz):
    dims = (nx, ny, nz)
    edges = []
    for ax in range(3):
        rng = [range(d + 1) for d in dims]
        rng[ax] = range(dims[ax])
        edges += [(ax, *p) for p in itertools.product(*rng)]
    return edges


def box_operator(nx, ny, nz):
    """C^T C over all faces of an nx x ny x nz fine box; interior = edges not on the box surface."""
    dims = (nx, ny, nz)
    edges = box_edges(*dims)
    idx = {e: n for n, e in enumerate(edges)}
    rows = []
    for ax in range(3):
        a, b = (ax + 1) % 3, (ax + 2) % 3
        rng = [range(d) for d in dims]
        rng[ax] = range(dims[ax] + 1)
        for p in itertools.product(*rng):
            row = np.zeros(len(edges))
            def e(axis, other, off):
                q = list(p)
                q[other] += off
                return idx[(axis, *q)]
            row[e(a, b, 0)] += 1
            row[e(b, a, 1)] += 1
            row[e(a, b, 1)] -= 1
            row[e(b, a, 0)] -= 1
            rows.append(row)
    C = np.array(rows)
    interior = np.array([n for n, (ax, *p) in enumerate(edges) if all(0 < p[d] < dims[d] for d in range(3) if d != ax)])
    return edges, C.T @ C, interior


def _box_index(edges, origins, n, comp_planes):
    """Flat indices (into the concatenated component arrays) of box edges for every box origin (z, y, x)."""
    offs = np.cumsum([0] + [p * n * n for p in comp_planes])
    z0, y0, x0 = [torch.as_tensor(o) for o in origins]
    cols = []
    for ax, i, j, k in edges:
        z, y, x = z0 + k, (y0 + j) % n, (x0 + i) % n
        cols.append(offs[ax] + (z * n + y) * n + x)
    return torch.stack(cols, -1)                          # (n_boxes, nE)


class Schwarz:
    """Fine field on a slab of coarse cells; wirebasket (fine edges on coarse edges) fixed, Ampere solved
    exactly on all other fine edges by alternating cell solves and two-cell (face) patch solves."""

    def __init__(self, omega_tilde, eps_f, Kc, n, device, r=R, dtype=torch.complex128):
        self.r, self.n, self.Kc, self.dev, self.dt = r, n, Kc, device, dtype
        self.planes = [r * Kc + 1, r * Kc + 1, r * Kc]
        self.eps = torch.cat([e.reshape(-1) for e in eps_f]).to(device, torch.float64)
        self.w2 = torch.as_tensor(np.asarray(omega_tilde) ** 2, device=device, dtype=dtype)
        Y = n // r
        KK, JJ, II = np.meshgrid(np.arange(Kc), np.arange(Y), np.arange(Y), indexing="ij")
        self.types = []
        cell = (r, r, r)
        e, CtC, inner = box_operator(*cell)
        org = (r * KK.ravel(), r * JJ.ravel(), r * II.ravel())
        self.types.append(self._prep(e, CtC, inner, org, n, write=inner))
        self.cube_idx = _box_index(e, org, n, self.planes).to(device)
        for ax in range(3):                               # two-cell patches across faces normal to ax
            dims = [r, r, r]
            dims[ax] = 2 * r
            e, CtC, inner = box_operator(*dims)
            # write back only the shared face edges (coordinate along ax == r, tangential)
            face = np.array([m for m in inner if e[m][0] != ax and e[m][1 + ax] == r])
            o = [r * KK.ravel(), r * JJ.ravel(), r * II.ravel()]   # (z, y, x)
            zi = {0: 2, 1: 1, 2: 0}[ax]
            o[zi] = o[zi] - r
            keep = o[0] >= 0 if ax == 2 else np.ones_like(o[0], bool)
            o = [v[keep] for v in o]
            self.types.append(self._prep(e, CtC, inner, tuple(o), n, write=face))

    def _prep(self, edges, CtC, inner, origins, n, write):
        bnd = np.setdiff1d(np.arange(len(edges)), inner)
        idx = _box_index(edges, origins, n, self.planes).to(self.dev)
        CtC = torch.as_tensor(CtC, device=self.dev, dtype=self.dt)
        pos = {m: t for t, m in enumerate(inner)}
        return dict(idx=idx, I=torch.as_tensor(inner, device=self.dev), B=torch.as_tensor(bnd, device=self.dev),
                    CII=CtC[np.ix_(inner, inner)], CIB=CtC[np.ix_(inner, bnd)],
                    wpos=torch.as_tensor([pos[m] for m in write], device=self.dev),
                    widx=torch.as_tensor(np.asarray(write), device=self.dev))

    def solve_type(self, x, t, chunk=2048):
        """x (F, nTot) global fine field; solve every box of type t and write back its 'write' edges."""
        out = x.clone()
        for a in range(0, t["idx"].shape[0], chunk):
            ix = t["idx"][a:a + chunk]                                    # (c, nE)
            eI = self.eps[ix[:, t["I"]]].to(self.dt)                        # (c, nI)
            A = t["CII"] - self.w2[:, None, None, None] * torch.diag_embed(eI)[None]      # (F, c, nI, nI)
            rhs = -(x[:, ix[:, t["B"]]] @ t["CIB"].T)                       # (F, c, nI)
            sol = torch.linalg.solve(A, rhs[..., None])[..., 0]
            out[:, ix[:, t["widx"]]] = sol[..., t["wpos"]]
        return out

    def run(self, x0, sweeps=4):
        x = x0
        for _ in range(sweeps):
            x = self.solve_type(x, self.types[0])
            for t in self.types[1:]:
                x = self.solve_type(x, t)
        return self.solve_type(x, self.types[0])

    def flatten(self, Ef):
        return torch.cat([e.reshape(e.shape[0], -1) for e in Ef], -1)

    def unflatten(self, x):
        out, s = [], 0
        for p in self.planes:
            m = p * self.n * self.n
            out.append(x[:, s:s + m].reshape(-1, p, self.n, self.n))
            s += m
        return out

    def residual(self, x, t):
        """Ampere residual (C^T C - w~^2 eps) x on the 'write' edges of every box of type t (F, boxes, nW)."""
        ix = t["idx"]
        I, B = t["I"], t["B"]
        xI, xB = x[:, ix[:, I]], x[:, ix[:, B]]
        r = xI @ t["CII"].T + xB @ t["CIB"].T - self.w2[:, None, None] * self.eps[ix[:, I]].to(self.dt)[None] * xI
        return r[..., t["wpos"]]

    def prior(self, corners, W):
        """Global fine field from per-cell bilinear values (corners (Kc, Y, X, F, 12) -> (F, nTot))."""
        vals = (corners @ W.T)                                              # (Kc, Y, X, F, nE)
        vals = vals.reshape(-1, vals.shape[-2], vals.shape[-1]).permute(1, 0, 2)  # (F, cells, nE)
        x = torch.zeros((vals.shape[0], int(sum(p * self.n * self.n for p in self.planes))), device=self.dev, dtype=self.dt)
        x[:, self.cube_idx] = vals
        return x
