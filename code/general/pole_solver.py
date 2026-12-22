"""Profiled propagation with Lorentz poles of one strength per pole and edge.

TorchFDTD's Lorentz shares one weight per edge over its poles, and its profiled stepper has no poles. Several
dispersive media in one common pole basis need a strength s_qe per pole and edge. Here the two pole kernels of
torchfdtd.hodge._kernels are compiled a second time with the weight read per pole, and a checkpointed profiled run
steps them, forward and transposed. The file uses TorchFDTD internals and is tested with TorchFDTD 1.8.0, 1.8.2 and 1.9.0.

    net = splg.Closure.from_pretrained("general").cuda()
    s = PoleSolver(net.w2, net.m)                    # 60 nm grid, time step 0.35, periodic faces
    material = net(eps_inf, strengths, slab=(z0, z1))
    E = s.run(material.metric.octants, prof, material.dispersion.values)
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from solver import ENGINE, Solver, cu

if ENGINE != "torchfdtd":
    raise RuntimeError("The per-pole solver steps TorchFDTD kernels. Unset SPLG_ENGINE=reference.")
from torchfdtd.cuda_bootstrap import prepare_cuda_kernels  # noqa: E402
from torchfdtd.hodge import _kernels  # noqa: E402
from torchfdtd.hodge._transpose import _Adjoint  # noqa: E402

# Fail here with a clear message, not in NVRTC, if a TorchFDTD release drops the internals this file compiles against.
_HELPERS = ("ade_state", "ade_delta_bar", "pole_edge", "GRID_IDX_R", "stencil(")
if any(name not in _kernels._SRC for name in _HELPERS) or not hasattr(_Adjoint, "step"):
    from importlib.metadata import version

    raise ImportError(f"pole_solver.py needs the Hodge kernel internals of TorchFDTD 1.8 or 1.9, found {version('torchfdtd')}")

# adef and adea of torchfdtd.hodge._kernels with one weight per edge and pole. W and dW are pole-major
# (NQ*B,Kp,NY,N), entry [q*B + b], so that every plane-indexed helper of TorchFDTD applies unchanged.
# The global coefficients are (1, w_q^2).
_POLES = r"""
__device__ __forceinline__ REAL ade_advance_edge_pp(REAL* p, REAL* j, const REAL* W, long long stride, long long ws,
        int poles, const REAL* coef, REAL dt, REAL e, bool inverse) {
    REAL current = 0;
    for (int q = 0; q < poles; ++q) {
        const long long index = stride * q;
        const REAL s = coef[2*q], w2 = coef[2*q+1], w = W[ws * q];
        REAL pq = p[index];
        REAL jq = j[index];
        if (!inverse) {
            ade_state<true>(pq, jq, dt * jq, dt, s, w, e, w2, false);
            p[index] = pq;
            j[index] = jq;
        } else {
            jq = jq - dt * (s * w * e - w2 * pq);
            j[index] = jq;
            p[index] = pq - dt * jq;
        }
        current += jq;
    }
    return current;
}
__device__ __forceinline__ REAL ade_transpose_edge_pp(REAL* pb, REAL* jb, const REAL* W, REAL* dW, long long stride,
        long long ws, int poles, const REAL* coef, REAL dt, REAL e) {
    REAL eb = 0;
    for (int q = 0; q < poles; ++q) {
        const long long index = stride * q;
        const REAL s = coef[2*q], w2 = coef[2*q+1], j = jb[index];
        eb += dt * s * W[ws * q] * j;
        dW[ws * q] += dt * s * j * e;
        const REAL p = ade_delta_bar<true>(pb[index], j, dt, w2);
        pb[index] = p;
        jb[index] = j + dt * p;
    }
    return eb;
}
extern "C" __global__ void adef_pp(int B, int P, int N, int NY, int NQ, REAL dt,
        const REAL* __restrict__ coef, int inverse, const REAL* __restrict__ wm,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez,
        const REAL* __restrict__ Wx, const REAL* __restrict__ Wy, const REAL* __restrict__ Wz,
        REAL* __restrict__ Px, REAL* __restrict__ Jx, REAL* __restrict__ Py, REAL* __restrict__ Jy,
        REAL* __restrict__ Pz, REAL* __restrict__ Jz, REAL* __restrict__ JSx, REAL* __restrict__ JSy,
        REAL* __restrict__ JSz, int K0, int NK) {
    GRID_IDX_R
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int Kp = c == 2 ? P - 1 : P;
        if (k >= Kp) break;
        const PoleEdge edge = pole_edge(b, k, j, i, Kp, N, NY, NQ);
        const long long ws = (long long)B * Kp * NY * N;
        const REAL* Wq = (c == 0 ? Wx : c == 1 ? Wy : Wz) + edge.id;
        bool any = false;
        for (int q = 0; q < NQ; ++q) any = any || (Wq[q * ws] != 0);
        if (wm && !any) continue;  // zero-initialized poles never see a drive here
        const REAL* E = c == 0 ? Ex : c == 1 ? Ey : Ez;
        const REAL e = wm ? stencil(E, b, k, j, i, Kp, N, NY, c, wm) : E[edge.id];
        REAL* p = c == 0 ? Px : c == 1 ? Py : Pz;
        REAL* current = c == 0 ? Jx : c == 1 ? Jy : Jz;
        REAL* sum = c == 0 ? JSx : c == 1 ? JSy : JSz;
        sum[edge.id] = ade_advance_edge_pp(p + edge.base, current + edge.base, Wq, edge.stride, ws, NQ, coef, dt, e,
                                           inverse);
    }
}
extern "C" __global__ void adea_pp(int B, int P, int N, int NY, int NQ, REAL dt,
        const REAL* __restrict__ coef, const REAL* __restrict__ wm,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez,
        const REAL* __restrict__ Wx, const REAL* __restrict__ Wy, const REAL* __restrict__ Wz,
        REAL* __restrict__ tx, REAL* __restrict__ ty, REAL* __restrict__ tz,
        REAL* __restrict__ Pbx, REAL* __restrict__ Jbx, REAL* __restrict__ Pby, REAL* __restrict__ Jby,
        REAL* __restrict__ Pbz, REAL* __restrict__ Jbz, REAL* __restrict__ dWx, REAL* __restrict__ dWy,
        REAL* __restrict__ dWz, int K0, int NK) {
    GRID_IDX_R
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int Kp = c == 2 ? P - 1 : P;
        if (k >= Kp) break;
        const PoleEdge edge = pole_edge(b, k, j, i, Kp, N, NY, NQ);
        const REAL* E = c == 0 ? Ex : c == 1 ? Ey : Ez;
        const REAL e = wm ? stencil(E, b, k, j, i, Kp, N, NY, c, wm) : E[edge.id];
        const long long ws = (long long)B * Kp * NY * N;
        const REAL* Wq = (c == 0 ? Wx : c == 1 ? Wy : Wz) + edge.id;
        REAL* dWq = (c == 0 ? dWx : c == 1 ? dWy : dWz) + edge.id;
        REAL* pb = c == 0 ? Pbx : c == 1 ? Pby : Pbz;
        REAL* jb = c == 0 ? Jbx : c == 1 ? Jby : Jbz;
        REAL* t = c == 0 ? tx : c == 1 ? ty : tz;
        const REAL eb = ade_transpose_edge_pp(pb + edge.base, jb + edge.base, Wq, dWq, edge.stride, ws, NQ, coef, dt,
                                              e);
        if (wm) t[edge.id] = eb;
        else t[edge.id] += eb;
    }
}
"""
_MOD = {}


def _pole_kernels(dtype, open_cpml):
    cp = prepare_cuda_kernels()
    key = (torch.cuda.current_device(), dtype, open_cpml)
    if key not in _MOD:
        real = "double" if dtype == torch.float64 else "float"
        mod = cp.RawModule(
            code=(_kernels._SRC + _POLES).replace("REAL", real),
            options=("--std=c++14", f"-DOPEN_CPML={int(open_cpml)}"),
        )
        _MOD[key] = {n: mod.get_function(n + "_pp") for n in ("adef", "adea")}
    return _MOD[key]


class _Run(torch.autograd.Function):
    """Exit-plane DFT accumulator of a checkpointed run, with gradients for Sx, Sy, Sz, OD, Wx, Wy, Wz."""

    @staticmethod
    def forward(ctx, cy, prof, Sx, Sy, Sz, OD, Wx, Wy, Wz):
        S = [v.detach().contiguous() for v in (Sx, Sy, Sz)]
        OD = None if OD is None else OD.detach().contiguous()
        W = None if Wx is None else [v.detach().contiguous() for v in (Wx, Wy, Wz)]
        B = Sx.shape[0]
        st = cy.new_state(B)
        acc = torch.zeros((B, cy.dft.shape[1], 2, 2, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype)
        need, snaps = any(ctx.needs_input_grad[2:]), []
        for n in range(cy.g.steps):
            if need and n % cy.chunk == 0:
                snaps.append({k: v.clone() for k, v in st.items()})
            cy.pstep(st, n, S, OD, W, prof, acc)
        ctx.saved = (cy, prof, S, OD, W, snaps)
        return acc

    @staticmethod
    @once_differentiable
    def backward(ctx, G):
        cy, prof, S, OD, W, snaps = ctx.saved
        ctx.saved = None
        G = G.contiguous()
        B, P = S[0].shape[0], cy.g.nz + 1
        st, A = cy.new_state(B), _Adjoint(cy, B, None, OD, W)

        def z(p):
            return torch.empty((B, p, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype)

        # Per step of a chunk: the weighted curl of the material transpose, and the new E that drives the poles.
        gk = [[z(P), z(P), z(P - 1)] for _ in range(min(cy.chunk, cy.g.steps))]
        ek = [[z(P), z(P), z(P - 1)] for _ in gk] if W is not None else None
        for c in reversed(range(len(snaps))):
            n0, n1 = c * cy.chunk, min((c + 1) * cy.chunk, cy.g.steps)
            for k, v in snaps[c].items():
                st[k].copy_(v)
            for n in range(n0, n1):
                cy.pstep(st, n, S, OD, W, prof, None, gk[n - n0])
                if W is not None:
                    for d, k in zip(ek[n - n0], ("Ex", "Ey", "Ez")):
                        d.copy_(st[k])
            for n in reversed(range(n0, n1)):
                A.step(n, S, None, G, gk[n - n0], None if W is None else ek[n - n0])
        return (None, None, *A.dS, A.dOD, *(A.dW if W is not None else (None,) * 3))


class PoleSolver(Solver):
    """general/solver.Solver on the 60 nm grid with poles w2 (omega_q**2 in grid units) and coupling stencil m."""

    def __init__(self, w2, m, stencils=None, dtype=torch.float32, device="cuda", chunk=32):
        if stencils is None:
            stencils = json.loads((Path(__file__).parent / "k0n0_60_0.35.json").read_text(encoding="utf8"))
        super().__init__(60, 0, dtype, device, chunk, stencils={k: stencils[k] for k in ("dt", "k0", "n0")})
        self.set_poles([(1.0, float(v)) for v in w2], m)
        self.k.update(_pole_kernels(self.dtype, self.open_cpml))

    def pstep(self, st, n, S, OD, W, prof, acc, keep=None):
        """E half step with the DFT before the source, profile source, poles, H half step."""
        dt, spec = float(self.g.courant), self.g.spec
        km = spec["k_mon"] if acc is not None else -1
        for _ in self.e_half_gen(st, n, S, None, OD, W, keep, dt, 0.0, km, acc, "x"):
            pass
        ks, w = spec["k_src"], float(self.wave[n])
        st["Ex"][:, ks].add_(prof[:, 0], alpha=w)
        st["Ey"][:, ks].add_(prof[:, 1], alpha=w)
        if W is not None:
            self.pole_update(st, W, dt, 0)
        self.h_half(st, n, dt)

    def _solve(self, Sx, Sy, Sz, OD, prof, W=None):
        B, P, n = Sx.shape[0], self.g.nz + 1, self.n
        if self.theta is not None or prof.requires_grad:
            raise ValueError("The per-pole solver supports periodic faces and fixed source profiles")
        if prof.shape != (B, 2, n, n) or prof.device != self.dev or prof.is_complex():
            raise ValueError("Expected a real transverse (B,2,N,N) profile on the solver device")
        for t, p in zip((Sx, Sy, Sz), (P, P, P - 1)):
            if t.shape != (B, p, n, n) or t.dtype != self.dtype or t.device != self.dev:
                raise ValueError(f"Expected scales of shape {(B, p, n, n)}, {self.dtype}, {self.dev}")
        self.active = None
        if W is not None:
            if [tuple(w.shape) for w in W] != [(B, self.nq, p, n, n) for p in (P, P, P - 1)]:
                raise ValueError("Expected three (B,Q,planes,N,N) strength arrays")
            if not all(bool((torch.isfinite(w) & (w >= 0)).all()) for w in W):
                raise ValueError("Need finite, nonnegative pole strengths")
            W = [w.to(self.dtype).transpose(0, 1).reshape(-1, *w.shape[2:]) for w in W]  # pole-major
        Wx, Wy, Wz = (None, None, None) if W is None else W
        return self._c(_Run.apply(self, prof.to(self.dtype).contiguous(), Sx, Sy, Sz, OD, Wx, Wy, Wz))

    def run(self, T, prof, strengths=None):
        """Octant tensors T (B, P, 8, 6, N, N) of eps_inf, source profiles (B, 2, N, N), and the strengths
        [x, y, z] of (B, Q, planes, N, N) of splg.poles.Strengths.values, or None without dispersion."""
        if T.ndim != 6 or T.shape[2:4] != (8, 6) or T.shape[-2:] != (self.n, self.n):
            raise ValueError("Need full, unpadded octant tensors")
        Sx, Sy, Sz, _, OD = cu.plane_inputs(T)
        return self._solve(Sx, Sy, Sz, OD, prof, strengths)
