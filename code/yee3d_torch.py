"""Reference (autograd) 3D Yee solver with a general symmetric positive Hodge operator on the E edges.

Periodic x, y; CPML along z; PEC beyond the CPML. Units: cell = 1, c = 1, eps0 = mu0 = 1.
Arrays are (B, z, y, x).  Ex, Ey, Hz live on node planes k = 0..Nz; Ez, Hx, Hy on half planes k+1/2.

Inverse-permittivity Hodge  K = K_loc + K_nl:
  K_loc  edge-triplet (octant) form: every node plane k owns one material slab; in a layer plane the four
         in-plane quadrants q of node (j, i) carry an SPD tensor T_q = [[xx, xy, 0], [xy, yy, 0], [0, 0, zz]]
         (q = 2*[qy<0] + [qx<0]); iso planes carry (1/eps) I.  K_loc <= max_q lambda_max(T_q) * I.
  K_nl   sum over components and axes of  D^T diag(a*kbar) D  +  L^T diag(b*kbar) L  (first and second
         differences of the same component), a, b >= 0, kbar the local diagonal of K_loc.  PSD by construction.
Stability: dt^2 * lambda_max(C K C^T) / 4 < 1 with lambda_max(C C^T) <= 12, i.e. ||K|| < 1/(3 dt^2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import common as cm

xp = lambda a: torch.roll(a, -1, -1)   # a[..., i+1]
xm = lambda a: torch.roll(a, 1, -1)    # a[..., i-1]
yp = lambda a: torch.roll(a, -1, -2)
ym = lambda a: torch.roll(a, 1, -2)


def source_waveform(times_s: np.ndarray) -> np.ndarray:
    """TorchFDTD's broadband plane-source pulse (400-700 nm), identical to the reference solver."""
    from torchfdtd import Source
    from torchfdtd.waveforms import source_time_signal
    src = Source(name="plane", kind="plane", injection="soft", normal="z", direction="+", center=(0, 0, 0),
                 size=(1, 1, 0), component="Ex", pulse="broadband", time_definition="wavelength",
                 wavelength_start=0.40, wavelength_stop=0.70)
    return source_time_signal(src, times_s)


@dataclass
class Grid:
    dx_nm: int
    courant: float                       # dt in cells (c = 1)
    n_lat: int | None = None             # lateral cells override (laterally uniform tests only)
    spec: dict = field(init=False)
    steps: int = field(init=False)
    dt_s: float = field(init=False)

    def __post_init__(self):
        self.spec = cm.grid_spec(self.dx_nm)
        self.dt_s = self.courant * self.dx_nm * 1e-9 / cm.C0
        self.steps = int(round(cm.T_PHYS_S / self.dt_s))

    @property
    def n(self):
        return self.n_lat or self.spec["nx"]

    @property
    def nz(self):
        return self.spec["nz"]

    def cpml(self, device, dtype, order=3, alpha_max=0.05):
        """CPML (kappa = 1) coefficients b, a on node planes (E) and half planes (H)."""
        nz, d, dt = self.nz, self.spec["pml"], self.courant
        smax = 0.8 * (order + 1)

        def coef(pos):
            depth = np.maximum(np.maximum(d - pos, pos - (nz - d)), 0.0) / d
            sig = smax * depth ** order
            alp = alpha_max * (1 - depth) * (depth > 0)
            b = np.exp(-(sig + alp) * dt)
            a = np.where(sig > 0, sig / (sig + alp + 1e-30) * (b - 1), 0.0)
            return (torch.tensor(b, device=device, dtype=dtype).view(-1, 1, 1),
                    torch.tensor(a, device=device, dtype=dtype).view(-1, 1, 1))
        be, ae = coef(np.arange(nz + 1, dtype=np.float64))
        bh, ah = coef(np.arange(nz, dtype=np.float64) + 0.5)
        return be, ae, bh, ah


@dataclass
class Hodge:
    """T_layer (B, 4 quads, 4 comps [xx, xy, yy, zz], N, N), shared by all layer planes; iso inverse eps
    per material (substrate, layer-unused, air); nonlocal coefficients (a_par, a_perp, b_par, b_perp)."""
    T_layer: torch.Tensor
    nl: torch.Tensor | None = None
    eps_sub: float = cm.EPS_SIO2
    eps_air: float = 1.0
    eps_layer_uniform: float | None = None   # reference runs: uniform layer material instead of T_layer
    k0: torch.Tensor | None = None           # (6,) dispersion stencil on edges: K = S K0 S + offdiag(K_loc)
    n0: torch.Tensor | None = None           # (6,) dispersion stencil on faces: H -= dt N0 curl E

    def plane_tensors(self, grid: Grid) -> torch.Tensor:
        """(B, Nz+1, 4, 4, N, N) per node plane. T_layer is (B, 4, 4, N, N) for every layer plane, or
        (B, 3, 4, 4, N, N) with separate tensors for the bottom, interior and top layer planes."""
        B, N = self.T_layer.shape[0], self.T_layer.shape[-1]
        dev, dt = self.T_layer.device, self.T_layer.dtype
        iso = lambda e: torch.tensor([1 / e, 0.0, 1 / e, 1 / e], device=dev, dtype=dt).view(1, 1, 1, 4, 1, 1).expand(B, 1, 4, 4, N, N)
        adj = {}
        if self.eps_layer_uniform is not None:
            sets = [iso(self.eps_layer_uniform)] * 3
        elif self.T_layer.dim() == 5:
            sets = [self.T_layer[:, None]] * 3
        elif self.T_layer.shape[1] == 3:
            sets = [self.T_layer[:, i:i + 1] for i in range(3)]
        else:                                         # 5 sets: substrate-adjacent, bottom, interior, top, air-adjacent
            sets = [self.T_layer[:, i:i + 1] for i in (1, 2, 3)]
            layer = grid.spec["layer_planes"]
            adj = {int(layer[0]) - 1: self.T_layer[:, 0:1], int(layer[-1]) + 1: self.T_layer[:, 4:5]}
        mats = grid.spec["plane_mat"].tolist()
        layer = grid.spec["layer_planes"]
        out = []
        for k, m in enumerate(mats):
            if k in adj:
                out.append(adj[k])
            elif m == 1:
                out.append(sets[0] if k == layer[0] else sets[2] if k == layer[-1] else sets[1])
            else:
                out.append(iso(self.eps_sub if m == 0 else self.eps_air))
        return torch.cat(out, 1)


# ---- full 3D (octant) form: T3 (B, P, 8, 6, N, N), entries [xx, yy, zz, xy, xz, yz] of the SPD tensor of
# octant o = bx + 2 by + 4 bz of node (k, j, i), with b* = 1 for the negative direction. The three edges that
# leave the node into octant o are Ex(k, j, i - bx), Ey(k, j - by, i), Ez(k - bz, j, i) (half plane k - bz).
_OCT = [(o & 1, (o >> 1) & 1, (o >> 2) & 1) for o in range(8)]


def _zup(gz):
    """Half-plane array (B, P-1, ...) seen from node plane k going up: gz[k], zero at the top node plane."""
    return torch.cat([gz, torch.zeros_like(gz[:, :1])], 1)


def _zdn(gz):
    """Half-plane array seen from node plane k going down: gz[k-1], zero at the bottom node plane."""
    return torch.cat([torch.zeros_like(gz[:, :1]), gz], 1)


def oct_diagonals(T3):
    """Diagonal of K_loc at Ex, Ey (node planes) and Ez (half planes) from octant tensors T3."""
    xx, yy, zz = T3[:, :, :, 0], T3[:, :, :, 1], T3[:, :, :, 2]
    sel = lambda t, bit, v: sum(t[:, :, o] for o, b in enumerate(_OCT) if b[bit] == v)
    kx = 0.125 * (sel(xx, 0, 0) + xp(sel(xx, 0, 1)))
    ky = 0.125 * (sel(yy, 1, 0) + yp(sel(yy, 1, 1)))
    kz = 0.125 * (sel(zz, 2, 0)[:, :-1] + sel(zz, 2, 1)[:, 1:])
    return kx, ky, kz


def apply_O3(gx, gy, gz, T3):
    """Off-diagonal part of K_loc (all xy, xz, yz octant couplings) applied to the edge vector."""
    Xb = (gx, xm(gx))
    Yb = (gy, ym(gy))
    Zb = (_zup(gz), _zdn(gz))
    xy, xz, yz = T3[:, :, :, 3], T3[:, :, :, 4], T3[:, :, :, 5]
    ax = [0, 0]
    ay = [0, 0]
    az = [0, 0]
    for o, (bx, by, bz) in enumerate(_OCT):
        ax[bx] = ax[bx] + xy[:, :, o] * Yb[by] + xz[:, :, o] * Zb[bz]
        ay[by] = ay[by] + xy[:, :, o] * Xb[bx] + yz[:, :, o] * Zb[bz]
        az[bz] = az[bz] + xz[:, :, o] * Xb[bx] + yz[:, :, o] * Yb[by]
    ox = 0.125 * (ax[0] + xp(ax[1]))
    oy = 0.125 * (ay[0] + yp(ay[1]))
    oz = 0.125 * (az[0][:, :-1] + az[1][:, 1:])
    return ox, oy, oz


def octants_from_planes(T):
    """Octant tensors of an extruded layer: every quadrant tensor [xx, xy, yy, zz] of a node plane serves the
    octants above and below the node, with no xz, yz coupling."""
    xx, xy, yy, zz = T[:, :, :, 0], T[:, :, :, 1], T[:, :, :, 2], T[:, :, :, 3]
    q6 = torch.stack([xx, yy, zz, xy, torch.zeros_like(xy), torch.zeros_like(xy)], 3)   # (B, P, 4, 6, N, N)
    return torch.cat([q6, q6], 2)


def k_diagonals(T):
    """Diagonal of K_loc at Ex, Ey (planes) and Ez (half planes) from plane tensors T (B,P,4,4,N,N)
    or octant tensors T3 (B,P,8,6,N,N)."""
    if T.shape[2] == 8:
        return oct_diagonals(T)
    xx, yy, zz = T[:, :, :, 0], T[:, :, :, 2], T[:, :, :, 3]
    kx = 0.25 * (xx[:, :, 0] + xx[:, :, 2] + xp(xx[:, :, 1]) + xp(xx[:, :, 3]))
    ky = 0.25 * (yy[:, :, 0] + yy[:, :, 1] + yp(yy[:, :, 2]) + yp(yy[:, :, 3]))
    zq = zz.sum(2)
    kz = 0.125 * (zq[:, :-1] + zq[:, 1:])
    return kx, ky, kz


_AXES = {"x": (xp, xm), "y": (yp, ym), "z": (lambda t: _shift_z(t, 1), lambda t: _shift_z(t, -1))}


def _Lop(f, axis):
    """-(second difference) along axis: symbol s = 4 sin^2(k/2) >= 0."""
    fwd, bwd = _AXES[axis]
    return 2 * f - fwd(f) - bwd(f)


def stencil(f, c, along):
    """f_c(L) f as the explicit 25-point stencil (radius 2) of the polynomial
    1 + c0 Lp + c1 (La+Lb) + c2 Lp^2 + c3 (La^2+Lb^2) + c4 Lp(La+Lb) + c5 La Lb, zero-padded along z:
    the principal submatrix of the infinite Toeplitz operator, so its spectrum lies in the symbol's range."""
    w = [float(v) for v in _weights(c)]
    a, b = [ax for ax in "xyz" if ax != along]
    sh = lambda t, ax, s: _AXES[ax][0](t) if s == 1 else (_AXES[ax][1](t) if s == -1 else (
        _shift_z(t, 2 * (1 if s > 0 else -1)) if ax == "z" else torch.roll(t, -s, -1 if ax == "x" else -2)))
    out = w[0] * f
    for s1 in (-1, 1):
        out = out + w[1] * sh(f, along, s1) + w[2] * sh(f, along, 2 * s1)
        out = out + w[3] * (sh(f, a, s1) + sh(f, b, s1)) + w[4] * (sh(f, a, 2 * s1) + sh(f, b, 2 * s1))
        for s2 in (-1, 1):
            out = out + w[5] * (sh(sh(f, along, s1), a, s2) + sh(sh(f, along, s1), b, s2))
            out = out + w[6] * sh(sh(f, a, s1), b, s2)
    return out


def _weights(c):
    c0, c1, c2, c3, c4, c5 = [float(v) for v in c]
    return (1 + 2 * c0 + 4 * c1 + 6 * c2 + 12 * c3 + 8 * c4 + 4 * c5, -c0 - 4 * c2 - 4 * c4, c2,
            -c1 - 4 * c3 - 2 * c4 - 2 * c5, c3, c4, c5)


def apply_K(gx, gy, gz, T, kd, nl, k0=None):
    """K g for the edge vector (gx, gy on node planes, gz on half planes)."""
    kx, ky, kz = kd
    if T.shape[2] == 8:
        offx, offy, offz = apply_O3(gx, gy, gz, T)
    else:
        xy = T[:, :, :, 1]
        offx = 0.25 * (xy[:, :, 0] * gy + xy[:, :, 2] * ym(gy) + xp(xy[:, :, 1] * gy) + xp(xy[:, :, 3] * ym(gy)))
        offy = 0.25 * (xy[:, :, 0] * gx + xy[:, :, 1] * xm(gx) + yp(xy[:, :, 2] * gx) + yp(xy[:, :, 3] * xm(gx)))
        offz = 0
    if k0 is not None:                       # K = S K0 S + offdiag(K_loc), S = sqrt(diag K_loc), K0 >= I
        sx, sy, sz = kx.sqrt(), ky.sqrt(), kz.sqrt()
        return (sx * stencil(sx * gx, k0, "x") + offx, sy * stencil(sy * gy, k0, "y") + offy,
                sz * stencil(sz * gz, k0, "z") + offz)
    ox = kx * gx + offx
    oy = ky * gy + offy
    oz = kz * gz + offz
    if nl is not None:
        a_par, a_perp, b_par, b_perp = nl
        ox = ox + _nl(gx, kx, a_par, b_par, a_perp, b_perp, along="x")
        oy = oy + _nl(gy, ky, a_par, b_par, a_perp, b_perp, along="y")
        oz = oz + _nl(gz, kz, a_par, b_par, a_perp, b_perp, along="z")
    return ox, oy, oz


def _shift_z(a, s):
    """a[..., k+s, :, :] with zero (Dirichlet) padding."""
    out = torch.zeros_like(a)
    if s > 0:
        out[:, :-s] = a[:, s:]
    else:
        out[:, -s:] = a[:, :s]
    return out


def _nl(g, kd, a_par, b_par, a_perp, b_perp, along):
    out = 0
    for axis in ("x", "y", "z"):
        a, b = (a_par, b_par) if axis == along else (a_perp, b_perp)
        if axis == "x":
            fwd, bwd = xp, xm
        elif axis == "y":
            fwd, bwd = yp, ym
        else:
            fwd, bwd = (lambda t: _shift_z(t, 1)), (lambda t: _shift_z(t, -1))
        kbar = 0.5 * (kd + fwd(kd))
        u = a * kbar * (fwd(g) - g)            # first difference at the mid point (i+1/2 along axis)
        out = out + (bwd(u) - u)               # D^T u
        lap = fwd(g) - 2 * g + bwd(g)
        out = out + b * _lap(kd * lap, fwd, bwd)   # L^T diag(b kd) L g, L symmetric
    return out


def _lap(v, fwd, bwd):
    return fwd(v) - 2 * v + bwd(v)


def k_bound(T, nl):
    """Rigorous upper bound on lambda_max(K)."""
    xx, xy, yy, zz = T[:, :, :, 0], T[:, :, :, 1], T[:, :, :, 2], T[:, :, :, 3]
    lam = 0.5 * (xx + yy) + torch.sqrt(0.25 * (xx - yy) ** 2 + xy ** 2)
    b = torch.maximum(lam, zz).amax()
    if nl is not None:
        a_par, a_perp, b_par, b_perp = nl
        kmax = torch.maximum(torch.maximum(xx, yy), zz).amax()
        b = b + kmax * (4 * a_par + 16 * b_par + 2 * (4 * a_perp + 16 * b_perp))
    return b


class Simulation:
    """Batched time-domain run; returns exit-plane DFT of Ex, Ey (B, F, 2, N, N) complex."""

    def __init__(self, grid: Grid, device="cuda", dtype=torch.float32, chunk=64):
        self.g, self.device, self.dtype, self.chunk = grid, device, dtype, chunk
        self.cpml = grid.cpml(device, dtype)
        t = (np.arange(grid.steps) + 1) * grid.dt_s
        self.wave = torch.tensor(source_waveform(t), device=device, dtype=dtype)
        f = cm.frequencies_hz()
        ph = 2 * np.pi * f[None, :] * t[:, None]
        self.dft = torch.tensor(np.stack([np.cos(ph), np.sin(ph)], -1) * grid.dt_s * 1e15, device=device,
                                dtype=dtype)                      # (steps, F, 2), dt in fs
        plane = lambda idx: torch.zeros(grid.nz + 1, device=device, dtype=dtype).index_fill_(0, torch.tensor(idx, device=device), 1.0).view(1, -1, 1, 1)
        self.src_mask = plane([grid.spec["k_src"]])
        self.interior = 1.0 - plane([0, grid.nz])                 # PEC planes k = 0, Nz

    def run(self, hodge: Hodge, pol="x", check_cfl=True, ade=None):
        """ade: optional Lorentz poles dict(coef=[(S_p, w0_p^2), ...] in grid units, W=(Wx, Wy, Wz) per-edge pole
        weights, m=None or the coefficients of the pole coupling stencil M): P_p'' + w0_p^2 P_p = S_p W (M E),
        explicit leapfrog (P with E, J = P' with H), e' = e + dt K (C^T h - M sum_p J_p)."""
        g = self.g
        T = hodge.plane_tensors(g).to(self.dtype)
        kd = k_diagonals(T)
        nl = None if hodge.nl is None else hodge.nl.to(self.dtype)
        k0 = None if hodge.k0 is None else hodge.k0.to(self.dtype)
        n0 = None if hodge.n0 is None else hodge.n0.to(self.dtype)
        if check_cfl:
            if k0 is None and n0 is None:
                kb = float(k_bound(T, nl))
                assert 3 * g.courant ** 2 * kb < 1, f"CFL violated: 3 dt^2 ||K|| = {3 * g.courant ** 2 * kb:.3f}"
            else:
                lam = self.lambda_max(T, kd, nl, k0, n0)
                assert g.courant ** 2 * lam / 4 < 0.98, f"CFL violated: dt^2 lambda_max/4 = {g.courant ** 2 * lam / 4:.3f}"
        B, N, nz = T.shape[0], g.n, g.nz
        z = lambda p: torch.zeros((B, p, N, N), device=self.device, dtype=self.dtype)
        st = dict(ex=z(nz + 1), ey=z(nz + 1), ez=z(nz), hx=z(nz), hy=z(nz), hz=z(nz + 1),
                  pex=z(nz + 1), pey=z(nz + 1), phx=z(nz), phy=z(nz),
                  acc=torch.zeros((B, self.dft.shape[1], 2, 2, N, N), device=self.device, dtype=self.dtype))
        if ade is not None:
            for q in range(len(ade["coef"])):
                for c, pz in (("x", nz + 1), ("y", nz + 1), ("z", nz)):
                    st[f"P{q}{c}"], st[f"J{q}{c}"] = z(pz), z(pz)
        keys = list(st)
        for s0 in range(0, g.steps, self.chunk):
            args = (s0, min(s0 + self.chunk, g.steps), T, kd, nl, k0, n0, pol, ade)
            vals = checkpoint(self._chunk, *args, *[st[k] for k in keys], use_reentrant=False) \
                if torch.is_grad_enabled() else self._chunk(*args, *[st[k] for k in keys])
            st = dict(zip(keys, vals))
        acc = st["acc"]                                            # (B, F, re/im, comp, N, N)
        return torch.complex(acc[:, :, 0], acc[:, :, 1])

    def lambda_max(self, T, kd, nl, k0, n0, iters=80):
        """Power-iteration estimate of lambda_max(N C K C^T) without CPML (stability certificate)."""
        g = self.g
        B, N, nz = T.shape[0], g.n, g.nz
        gen = torch.Generator(device=self.device).manual_seed(0)
        h = [torch.randn((B, p, N, N), generator=gen, device=self.device, dtype=self.dtype) for p in (nz, nz, nz + 1)]
        lam = 0.0
        with torch.no_grad():
            for _ in range(iters):
                hx, hy, hz = h
                gx = torch.zeros((B, nz + 1, N, N), device=self.device, dtype=self.dtype)
                gy = torch.zeros_like(gx)
                gx[:, 1:-1] = (hz - ym(hz))[:, 1:-1] - (hy[:, 1:] - hy[:, :-1])
                gy[:, 1:-1] = (hx[:, 1:] - hx[:, :-1]) - (hz - xm(hz))[:, 1:-1]
                gz = (hy - xm(hy)) - (hx - ym(hx))
                ex, ey, ez = apply_K(gx, gy, gz, T, kd, nl, k0)
                ex, ey = ex * self.interior, ey * self.interior
                cx = (yp(ez) - ez) - (ey[:, 1:] - ey[:, :-1])
                cy = (ex[:, 1:] - ex[:, :-1]) - (xp(ez) - ez)
                cz = (xp(ey) - ey) - (yp(ex) - ex)
                if n0 is not None:
                    cx, cy, cz = stencil(cx, n0, "x"), stencil(cy, n0, "y"), stencil(cz, n0, "z")
                nrm = torch.sqrt(sum((c ** 2).sum() for c in (cx, cy, cz)))
                lam = float(nrm / torch.sqrt(sum((c ** 2).sum() for c in h)))
                h = [c / nrm for c in (cx, cy, cz)]
        return lam

    def _chunk(self, n0, n1, T, kd, nl, k0, nn0, pol, ade, ex, ey, ez, hx, hy, hz, pex, pey, phx, phy, acc, *poles):
        g, dt = self.g, self.g.courant
        npole = 0 if ade is None else len(ade["coef"])
        PJ = [list(poles[6 * q:6 * q + 6]) for q in range(npole)]          # Px, Jx, Py, Jy, Pz, Jz
        be, ae, bh, ah = self.cpml
        km = g.spec["k_mon"]
        for n in range(n0, n1):
            # ---- E update: g = curl H (CPML on d/dz), E += dt K g on interior planes
            dhy = torch.zeros_like(ex)
            dhy[:, 1:-1] = hy[:, 1:] - hy[:, :-1]
            dhx = torch.zeros_like(ey)
            dhx[:, 1:-1] = hx[:, 1:] - hx[:, :-1]
            pex = be * pex + ae * dhy
            pey = be * pey + ae * dhx
            gx = ((hz - ym(hz)) - (dhy + pex)) * self.interior
            gy = ((dhx + pey) - (hz - xm(hz))) * self.interior
            gz = (hy - xm(hy)) - (hx - ym(hx))
            if npole:
                jx, jy, jz = sum(PJ[q][1] for q in range(npole)), sum(PJ[q][3] for q in range(npole)), sum(PJ[q][5] for q in range(npole))
                if ade.get("m") is not None:                       # dispersion-optimized pole coupling M
                    jx, jy, jz = stencil(jx, ade["m"], "x"), stencil(jy, ade["m"], "y"), stencil(jz, ade["m"], "z")
                gx, gy, gz = gx - jx * self.interior, gy - jy * self.interior, gz - jz
            ox, oy, oz = apply_K(gx, gy, gz, T, kd, nl, k0)
            ex = ex + dt * ox
            ey = ey + dt * oy
            ez = ez + dt * oz
            ex, ey = ex * self.interior, ey * self.interior     # PEC planes k = 0, Nz
            if pol == "x":
                ex = ex + self.wave[n] * self.src_mask
            else:
                ey = ey + self.wave[n] * self.src_mask
            # ---- Lorentz poles: P += dt J; J += dt (S W e - w0^2 P)
            me = (ex, ey, ez) if npole == 0 or ade.get("m") is None else \
                (stencil(ex, ade["m"], "x"), stencil(ey, ade["m"], "y"), stencil(ez, ade["m"], "z"))
            for q in range(npole):
                Sq, w2 = ade["coef"][q]
                for c, (e_c, W_c) in enumerate(zip(me, ade["W"])):
                    P_ = PJ[q][2 * c] + dt * PJ[q][2 * c + 1]
                    PJ[q][2 * c + 1] = PJ[q][2 * c + 1] + dt * (Sq * W_c * e_c - w2 * P_)
                    PJ[q][2 * c] = P_
            # ---- H update: H -= dt curl E (CPML on d/dz)
            dey = ey[:, 1:] - ey[:, :-1]
            dex = ex[:, 1:] - ex[:, :-1]
            phx = bh * phx + ah * dey
            phy = bh * phy + ah * dex
            cx = (yp(ez) - ez) - (dey + phx)
            cy = (dex + phy) - (xp(ez) - ez)
            cz = (xp(ey) - ey) - (yp(ex) - ex)
            if nn0 is not None:
                cx, cy, cz = stencil(cx, nn0, "x"), stencil(cy, nn0, "y"), stencil(cz, nn0, "z")
            hx = hx - dt * cx
            hy = hy - dt * cy
            hz = hz - dt * cz
            # ---- DFT of the exit-plane tangential E at t = (n+1) dt
            w = self.dft[n]                                         # (F, 2)
            mon = torch.stack([ex[:, km], ey[:, km]], 1)            # (B, 2, N, N)
            acc = acc + w[None, :, :, None, None, None] * mon[:, None, None]
        return (ex, ey, ez, hx, hy, hz, pex, pey, phx, phy, acc, *[a for q in range(npole) for a in PJ[q]])
