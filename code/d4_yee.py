"""Symmetry-reduced solver: a mirror-symmetric (D2 or D4) structure under x-polarized normal incidence, solved on one
quarter of the periodic cell with mirror ghost cells (4x fewer cells, same fields).

With mirror planes x = 0 and y = 0 through the lens centre (coarse node planes i0 = N/2 and, by periodicity, i = N),
the fields of the symmetric structure have definite parities: under x -> -x, Ex, Hy, Hz are even and Ey, Ez, Hx odd
(PEC-like plane); under y -> -y, Ex, Ez, Hy are even and Ey, Hx, Hz odd (PMC-like plane). The quarter keeps the
coarse nodes i0..N in x and y; local planes carry GH ghost cells on every side that are refilled after every kernel
whose output is read at lateral neighbours (the pauses of cuda_yee's generators) with the mirror images, sign by
parity (kernel mfill). The kernels themselves are unchanged. Static inputs: S, W even; the octant pair couplings
OD change channel (bx or by flips) and sign (xy, xz under x; xy, yz under y).

Gradients: a quarter entry stands for 1, 2 or 4 entries of the full cell (1 per axis on a mirror plane for
node-staggered entries, 2 otherwise); the adjoint source is divided and the input gradients multiplied accordingly,
so that the gradients are those of the full symmetric cell with respect to the quarter's parameters.
Staggering (x, y): Ex (half, node), Ey (node, half), Ez (node, node); Hx (node, half), Hy (half, node),
Hz (half, half)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import cuda_yee as reference

GH = 2
E_LIKE = ("g", "E", "JS", "t", "Ebar", "gbar")
#           z-half  x-half  x-odd   y-half  y-odd
_E = [(0, 1, 0, 0, 0), (0, 0, 1, 1, 1), (1, 0, 1, 0, 0)]          # Ex, Ey, Ez
_H = [(1, 0, 1, 1, 1), (1, 1, 0, 0, 0), (0, 1, 0, 1, 1)]          # Hx, Hy, Hz


def _kinds(spec, axis, parity=True):
    out = []
    for zh, xh, xo, yh, yo in spec:
        half, odd = (xh, xo) if axis == 0 else (yh, yo)
        out.append(zh | (2 * half) | (4 * odd if parity else 0))
    return out


def mirror_fill(cy, Nq, arrays, spec, parity=True):
    """Ghost cells of three local arrays (B, planes, NY, NX) from their mirror images (x, then y)."""
    for axis in (0, 1):
        _mirror_axis(cy, Nq, arrays, axis, _kinds(spec, axis, parity))


def _mirror_axis(cy, Nq, arrays, axis, kinds):
    if not isinstance(cy, reference.CudaYee):
        cy.mirror_halo(arrays, axis, kinds, GH)
        return
    B, P = next(a for a in arrays if a is not None).shape[0], cy.g.nz + 1
    no = cy.ny if axis == 0 else cy.nx
    cy._launch_ext("mfill", (no, 2 * GH + 3, B * P * 3), B, P, cy.nx, cy.ny, GH, Nq, axis, *kinds, *arrays)


class MirrorComm:
    """drive() of a quarter domain: ghost cells refilled from mirror images at every pause."""

    def __init__(self, cy, Nq):
        self.cy, self.Nq = cy, Nq

    def drive(self, gens):
        (gen,) = gens
        for name, arrs in gen:
            mirror_fill(self.cy, self.Nq, arrs, _E if name in E_LIKE else _H)


# octant pair channels under the mirrors: (permutation, sign)
_ODX = ([1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10, 11], [-1] * 8 + [1] * 4)
_ODY = ([2, 3, 0, 1, 4, 5, 6, 7, 9, 8, 11, 10], [-1] * 4 + [1] * 4 + [-1] * 4)


def _mirror_od(OD, Nq, axis):
    """Ghost cells (and the mirror-plane symmetry) of OD (B, P, 12, NY, NX) along one axis, node-staggered."""
    perm, sign = _ODX if axis == 0 else _ODY
    sg = torch.tensor(sign, device=OD.device, dtype=OD.dtype).view(1, 1, 12, 1, 1)
    dim = -1 if axis == 0 else -2
    img = lambda idx: OD.index_select(dim, torch.tensor(idx, device=OD.device))[:, :, perm] * sg
    for l in (GH, GH + Nq):                                            # plane nodes: symmetric part
        sl = [slice(None)] * 5
        sl[dim] = slice(l, l + 1)
        OD[tuple(sl)] = 0.5 * (OD[tuple(sl)] + img([l]))
    low = [GH + k for k in range(GH, 0, -1)]                           # ghosts GH-k <- GH+k
    high = [GH + Nq - k for k in range(1, GH + 1)]                     # ghosts GH+Nq+k <- GH+Nq-k
    sl = [slice(None)] * 5
    sl[dim] = slice(0, GH)
    OD[tuple(sl)] = img(low)
    sl[dim] = slice(GH + Nq + 1, GH + Nq + 1 + GH)
    OD[tuple(sl)] = img(high)


def fill_inputs(cy, Nq, S, W, OD):
    """Mirror ghosts of the static inputs (in place): S, W even (E-like staggering), OD with channel maps."""
    mirror_fill(cy, Nq, list(S), _E, parity=False)
    if W is not None:
        mirror_fill(cy, Nq, list(W), _E, parity=False)
    if OD is not None:
        _mirror_od(OD, Nq, 0)
        _mirror_od(OD, Nq, 1)


def _mult(n, half, dev, dtype):
    """Multiplicity of the quarter entries 0..n-1 (interior) along one axis: node entries on a plane count once."""
    m = torch.full((n,), 2.0, device=dev, dtype=dtype)
    if not half:
        m[0] = m[n - 1] = 1.0
    return m


def mult_map(Nq, spec_c, dev, dtype):
    """(Nq+1, Nq+1) multiplicities of one component (x-half / y-half from its staggering); half entries beyond the
    interior (index Nq) are 0."""
    zh, xh, xo, yh, yo = spec_c
    mx, my = _mult(Nq + 1, xh, dev, dtype), _mult(Nq + 1, yh, dev, dtype)
    if xh:
        mx[Nq] = 0
    if yh:
        my[Nq] = 0
    return my[:, None] * mx[None, :]


def _adjoint(cy):
    """Select the transpose paired with this stepper, including paper-only runs."""
    if isinstance(cy,reference.CudaYee):
        return reference
    from torchfdtd.hodge.cuda import adjoint as backend
    return backend


class _RunQuarter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cy, Nq, pol, interval, trace, segments, Sx, Sy, Sz, OD, Wx, Wy, Wz):
        S = [t.detach().clone().contiguous() for t in (Sx, Sy, Sz)]
        W = None if Wx is None else [t.detach().clone().contiguous() for t in (Wx, Wy, Wz)]
        OD = None if OD is None else OD.detach().clone().contiguous()
        fill_inputs(cy, Nq, S, W, OD)
        need = any(ctx.needs_input_grad[6:])
        comm = MirrorComm(cy, Nq)
        cu = _adjoint(cy)
        run = cu.graph_run(cy, S, None, OD, W, pol, interval, trace, need, segments, drive=lambda g: comm.drive([g]))
        if run is None:
            run = cu.RevRun(cy, S, None, OD, W, pol, interval, trace, need, segments)
            comm.drive([run.forward()])
        ctx.run, ctx.cy, ctx.Nq = run, cy, Nq
        return run.acc[..., GH:GH + Nq + 1, GH:GH + Nq + 1].contiguous()

    @staticmethod
    def backward(ctx, G):
        run, cy, Nq = ctx.run, ctx.cy, ctx.Nq
        ctx.run = None
        dev, dt = G.device, G.dtype
        Gf = torch.zeros_like(run.acc)
        for c in range(2):                                                 # Ex, Ey of the exit plane
            m = mult_map(Nq, _E[c], dev, dt)
            Gf[:, :, :, c, GH:GH + Nq + 1, GH:GH + Nq + 1] = torch.where(m > 0, G[:, :, :, c] / m.clamp_min(1), 0)
        if isinstance(run, _adjoint(cy).GraphRun):
            run.backward(Gf)
        else:
            MirrorComm(cy, Nq).drive([run.backward(Gf)])
        dSx, dSy, dSz, _, dOD, dWx, dWy, dWz = run.grads
        out = []
        for d, spec in zip((dSx, dSy, dSz, dOD, dWx, dWy, dWz), (*_E, (0, 0, 0, 0, 0), *_E)):
            if d is not None:
                core = d[..., GH:GH + Nq + 1, GH:GH + Nq + 1] * mult_map(Nq, spec, dev, dt)
                d = torch.zeros_like(d)
                d[..., GH:GH + Nq + 1, GH:GH + Nq + 1] = core
            out.append(d)
        return (None, None, None, None, None, None, *out)


def quarter_cy(cy, Nq):
    """Size the solver cy for the quarter: local planes (Nq + 1 + 2 GH)^2."""
    cy.ny = cy.nx = Nq + 1 + 2 * GH
    return cy


def run_quarter(cy, Nq, Sx, Sy, Sz, OD, W, pol="x", reverse="auto", trace="auto", active=None, segments=1):
    """Exit-plane DFT (B, F, 2, Nq+1, Nq+1) complex of the quarter (nodes i0..N), the full cell being the mirror
    extension. Inputs: quarter tensors (B, planes, Nq+1, Nq+1) (OD (B, P, 12, ...)); differentiable."""
    assert pol == "x", "the parities assume x polarization"
    pad = lambda t: None if t is None else F.pad(t, (GH, GH, GH, GH))
    cy.active = None if active is None else (max(int(active[0]), 0), min(int(active[1]), cy.g.nz))
    interval = _adjoint(cy).interior_interval(cy) if reverse == "auto" else tuple(reverse)
    Wx, Wy, Wz = (None, None, None) if W is None else W
    acc = _RunQuarter.apply(cy, Nq, pol, interval, trace, segments, pad(Sx), pad(Sy), pad(Sz), pad(OD),
                            pad(Wx), pad(Wy), pad(Wz))
    return torch.complex(acc[:, :, 0], acc[:, :, 1])


def _unfold_idx(N, Nq, half, odd, dev):
    """Index into the quarter (0..Nq) and sign of every full-cell entry 0..N-1 along one axis."""
    i0 = N // 2
    idx, sgn = np.zeros(N, dtype=np.int64), np.ones(N)
    for i in range(N):
        if half:                                                           # position i + 1/2
            if i >= i0:
                idx[i] = i - i0
            else:
                idx[i], sgn[i] = i0 - i - 1, (-1 if odd else 1)
        else:
            if i >= i0:
                idx[i] = i - i0
            elif i == 0:
                idx[i] = Nq
            else:
                idx[i], sgn[i] = i0 - i, (-1 if odd else 1)
    return torch.tensor(idx, device=dev), torch.tensor(sgn, device=dev)


def unfold(q, N, spec_c):
    """Full-cell (..., N, N) array of one component from its quarter (..., Nq+1, Nq+1); differentiable."""
    Nq = N // 2
    zh, xh, xo, yh, yo = spec_c
    ix, sx = _unfold_idx(N, Nq, xh, xo, q.device)
    iy, sy = _unfold_idx(N, Nq, yh, yo, q.device)
    t = q.index_select(-1, ix) * sx.to(q.real.dtype)
    return t.index_select(-2, iy) * sy.to(q.real.dtype)[:, None]


def unfold_exit(E):
    """(B, F, 2, Nq+1, Nq+1) quarter exit field (Ex, Ey) -> (B, F, 2, N, N) full cell."""
    N = 2 * (E.shape[-1] - 1)
    return torch.stack([unfold(E[:, :, 0], N, _E[0]), unfold(E[:, :, 1], N, _E[1])], 2)


def unfold_od(q, N):
    """Full-cell OD (B, P, 12, N, N) from the quarter (node-staggered, channel maps of the mirrors)."""
    Nq = N // 2
    ix, _ = _unfold_idx(N, Nq, 0, 0, q.device)
    iy, _ = _unfold_idx(N, Nq, 0, 0, q.device)
    i0 = N // 2
    fx = torch.tensor([1 <= i < i0 for i in range(N)], device=q.device)       # entries that are mirror images in x
    fy = torch.tensor([1 <= j < i0 for j in range(N)], device=q.device)
    t = q.index_select(-1, ix)
    px, sxg = _ODX
    tm = t[:, :, px] * torch.tensor(sxg, device=q.device, dtype=q.dtype).view(1, 1, 12, 1, 1)
    t = torch.where(fx.view(1, 1, 1, 1, -1), tm, t)
    t = t.index_select(-2, iy)
    py, syg = _ODY
    tm = t[:, :, py] * torch.tensor(syg, device=q.device, dtype=q.dtype).view(1, 1, 12, 1, 1)
    return torch.where(fy.view(1, 1, 1, -1, 1), tm, t)


# ---------------- the quarter cut into y strips (multi-GPU, dist_yee communicators) ----------------
# The quarter's node rows 0..Nq are split into strips over ranks (or over the strips of one process). Every strip
# has GH ghost rows and columns. At every pause its x ghosts are refilled from the mirror images (kernel mfill, all
# local rows), then the ghost rows of the strip edges inside the quarter come from the neighbours (the exchange of the
# dist_yee communicator), and the first and the last strip refill their outer ghost rows from the y mirror images
# (below, torch, the rows of mfill along y). Ghost corners are therefore those of the undivided quarter.

def quarter_rows(Nq, nstrips, s):
    """Node rows [r0, r1) of strip s of the quarter's Nq + 1 rows, as even as possible."""
    base, rem = divmod(Nq + 1, nstrips)
    r0 = s * base + min(s, rem)
    r1 = r0 + base + (1 if s < rem else 0)
    assert r1 - r0 > 2 * GH, "every strip needs more than 2 GH rows"
    return r0, r1


_YIDX = {}


def _ymirror(a, kind, plane, side):
    """y mirror ghost rows of a local array (..., NY, NX) about the node row `plane`, below it (side "low") or above
    it ("high"), as mfill along y: kind bit 2 half-staggered in y, bit 4 odd (the node values on the plane vanish)."""
    half, odd = bool(kind & 2), bool(kind & 4)
    key = (plane, side, half, a.device)
    if key not in _YIDX:
        if side == "low":
            dst = list(range(plane - GH, plane))
            src = [2 * plane - d - (1 if half else 0) for d in dst]
        elif half:
            dst = list(range(plane, plane + GH + 1))
            src = [2 * plane - 1 - d for d in dst]
        else:
            dst = list(range(plane + 1, plane + GH + 1))
            src = [2 * plane - d for d in dst]
        _YIDX[key] = (torch.tensor(dst, device=a.device), torch.tensor(src, device=a.device))
    dst, src = _YIDX[key]
    img = a.index_select(-2, src)
    a.index_copy_(a.dim() - 2, dst, -img if odd else img)
    if odd and not half:
        a.select(-2, plane).zero_()


def _mirror_od_side(OD, plane, side):
    """OD (B, P, 12, NY, NX) along y at one strip edge: the symmetric part on the plane row, ghost rows from the
    mirror images (channel map of the y mirror), as _mirror_od(OD, Nq, 1) on that side."""
    perm, sign = _ODY
    sg = torch.tensor(sign, device=OD.device, dtype=OD.dtype).view(1, 1, 12, 1, 1)
    img = lambda idx: OD.index_select(-2, torch.tensor(idx, device=OD.device))[:, :, perm] * sg
    OD[..., plane:plane + 1, :] = 0.5 * (OD[..., plane:plane + 1, :] + img([plane]))
    if side == "low":
        OD[..., plane - GH:plane, :] = img([plane + k for k in range(GH, 0, -1)])
    else:
        OD[..., plane + 1:plane + GH + 1, :] = img([plane - k for k in range(1, GH + 1)])


class D4Strips:
    """Strips of the quarter handled by this process: comm (dist_yee.LocalComm with all strips, or NcclComm with
    one strip per rank), cys (one CudaYee per local strip), sids (their strip indices of nstrips)."""

    def __init__(self, comm, cys, Nq, sids, nstrips):
        self.comm, self.cys, self.Nq, self.sids, self.nstrips = comm, cys, Nq, list(sids), nstrips
        self.rows = [quarter_rows(Nq, nstrips, s) for s in self.sids]
        self.nyl = [r1 - r0 for r0, r1 in self.rows]
        for cy, n in zip(self.cys, self.nyl):
            cy.ny, cy.nx = n + 2 * GH, Nq + 1 + 2 * GH
        self._mult = {}

    def _edges(self, i):
        """(low, high) y mirror planes (local rows) of local strip i, None inside the quarter."""
        s, n = self.sids[i], self.nyl[i]
        return (GH if s == 0 else None), (GH + n - 1 if s == self.nstrips - 1 else None)

    def _y(self, i, arrays, spec, parity=True):
        lo, hi = self._edges(i)
        for a, k in zip(arrays, _kinds(spec, 1, parity)):
            if a is None:
                continue
            if lo is not None:
                _ymirror(a, k, lo, "low")
            if hi is not None:
                _ymirror(a, k, hi, "high")

    def _x(self, i, arrays, spec, parity=True):
        cy = self.cys[i]
        _mirror_axis(cy, self.Nq, arrays, 0, _kinds(spec, 0, parity))

    def fill(self, per_strip, spec, parity=True):
        """Ghost cells of three arrays per local strip: x mirrors, neighbour rows, y mirrors at the quarter edges."""
        for i, arrs in enumerate(per_strip):
            self._x(i, arrs, spec, parity)
        self.comm.exchange([tuple(a for a in arrs if a is not None) for arrs in per_strip])
        for i, arrs in enumerate(per_strip):
            self._y(i, arrs, spec, parity)

    def fill_static(self, S, W, OD):
        """Static inputs per local strip (S, W even with the E staggering; OD with the channel maps)."""
        n = len(self.cys)
        for i in range(n):
            self._x(i, S[i], _E, parity=False)
            if W[i] is not None:
                self._x(i, W[i], _E, parity=False)
            if OD[i] is not None:
                _mirror_od(OD[i], self.Nq, 0)
        self.comm.exchange([tuple(S[i]) + (tuple(W[i]) if W[i] is not None else ()) + ((OD[i],) if OD[i] is not None else ())
                            for i in range(n)])
        for i in range(n):
            self._y(i, S[i], _E, parity=False)
            if W[i] is not None:
                self._y(i, W[i], _E, parity=False)
            if OD[i] is not None:
                lo, hi = self._edges(i)
                if lo is not None:
                    _mirror_od_side(OD[i], lo, "low")
                if hi is not None:
                    _mirror_od_side(OD[i], hi, "high")

    def drive(self, gens):
        while True:
            items = [next(g, None) for g in gens]
            if items[0] is None:
                assert all(it is None for it in items)
                return
            assert len({it[0] for it in items}) == 1, "strips out of step"
            self.fill([it[1] for it in items], _E if items[0][0] in E_LIKE else _H)

    def mult(self, i, spec, dev, dtype):
        """Multiplicities (nyl, Nq + 1) of the rows of local strip i for one staggering."""
        key = (i, tuple(spec), dev, dtype)
        if key not in self._mult:
            r0, r1 = self.rows[i]
            self._mult[key] = mult_map(self.Nq, spec, dev, dtype)[r0:r1].contiguous()
        return self._mult[key]


class _RunQuarterStrips(torch.autograd.Function):
    @staticmethod
    def forward(ctx, d4s, pol, interval, trace, segments, *flat):
        k, n = 7, len(d4s.cys)
        pad = lambda t: None if t is None else F.pad(t.detach(), (GH, GH, GH, GH)).contiguous()
        S, W, OD = [], [], []
        for i in range(n):
            Sx, Sy, Sz, od, Wx, Wy, Wz = flat[i * k:(i + 1) * k]
            S.append([pad(Sx), pad(Sy), pad(Sz)])
            W.append(None if Wx is None else [pad(Wx), pad(Wy), pad(Wz)])
            OD.append(pad(od))
        d4s.fill_static(S, W, OD)
        need = any(ctx.needs_input_grad[5:])
        runs = [_adjoint(cy).RevRun(cy, S[i], None, OD[i], W[i], pol, interval, trace, need, segments) for i, cy in enumerate(d4s.cys)]
        d4s.drive([r.forward() for r in runs])
        ctx.d4s, ctx.runs = d4s, runs
        Nq = d4s.Nq
        return tuple(r.acc[..., GH:GH + nyl, GH:GH + Nq + 1].contiguous() for r, nyl in zip(runs, d4s.nyl))

    @staticmethod
    def backward(ctx, *G):
        d4s, runs = ctx.d4s, ctx.runs
        ctx.runs = None
        Nq = d4s.Nq
        full = []
        for i, (r, g) in enumerate(zip(runs, G)):
            gf = torch.zeros_like(r.acc)
            for c in range(2):                                             # Ex, Ey of the exit plane
                m = d4s.mult(i, _E[c], g.device, g.dtype)
                gf[:, :, :, c, GH:GH + d4s.nyl[i], GH:GH + Nq + 1] = torch.where(m > 0, g[:, :, :, c] / m.clamp_min(1), 0)
            full.append(gf)
        d4s.drive([r.backward(gf) for r, gf in zip(runs, full)])
        out = []
        for i, r in enumerate(runs):
            dSx, dSy, dSz, _, dOD, dWx, dWy, dWz = r.grads
            for d, spec in zip((dSx, dSy, dSz, dOD, dWx, dWy, dWz), (*_E, (0, 0, 0, 0, 0), *_E)):
                out.append(None if d is None else
                           d[..., GH:GH + d4s.nyl[i], GH:GH + Nq + 1] * d4s.mult(i, spec, d.device, d.dtype))
        return (None, None, None, None, None, *out)


def run_quarter_strips(d4s, inputs, pol="x", reverse="auto", trace="auto", active=None, segments=1):
    """Exit-plane DFT (B, F, 2, nyl, Nq + 1) complex of every local strip of the quarter (its rows r0..r1 - 1 of the
    nodes i0..N), the full cell being the mirror extension. inputs[i] = (Sx, Sy, Sz, OD, (Wx, Wy, Wz)) of local
    strip i on its interior rows (B, planes, nyl, Nq + 1) (OD (B, P, 12, nyl, Nq + 1)); differentiable. One strip
    is run_quarter."""
    assert pol == "x", "the parities assume x polarization"
    cys = d4s.cys
    for cy in cys:
        cy.active = None if active is None else (max(int(active[0]), 0), min(int(active[1]), cy.g.nz))
    interval = _adjoint(cys[0]).interior_interval(cys[0]) if reverse == "auto" else tuple(reverse)
    flat = []
    for Sx, Sy, Sz, OD, W in inputs:
        flat += [Sx, Sy, Sz, OD, *(W if W is not None else (None, None, None))]
    accs = _RunQuarterStrips.apply(d4s, pol, interval, trace, segments, *flat)
    return [torch.complex(a[:, :, 0], a[:, :, 1]) for a in accs]
