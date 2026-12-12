"""General dielectric front end of the CUDA Yee solver: the whole domain is a permittivity volume on 20 nm voxels
(lossless, non-dispersive), the source is any transverse (Ex, Ey) profile on the source plane (plane waves of any
polarization and lateral order, waveguide modes), and the lateral faces are periodic or absorbing.

Lateral absorber: after every half step the fields are multiplied by d(x, y) = exp(-sigma dt), a matched electric and
magnetic conductivity with a graded profile (not covered by the stability proof, like the CPML; see test_stability). The DFT is taken of
the damped field, which keeps the transposed step exact: Hbar <- d Hbar, (curl^T, DFT^T), Ebar <- d Ebar.

Bloch faces: u(x + L) = exp(i theta) u(x) with any phase per sample. The complex field is a pair of real runs (first half of the
batch: real part) on planes with two ghost cells per side, refreshed with the phase rotation after every kernel whose output is
read at neighbours (the pauses of dist_yee). The transposed step reads its neighbours through the transposed rotation, which is
the same refresh, so the adjoint needs no other change.

The kernels of cuda_yee are used unchanged. Lengths in nm; the coarse cell is 60 nm."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import metrics as mt  # noqa: E402
import prep_cuda  # noqa: E402
import tio2  # noqa: E402
import yee3d_torch as yt  # noqa: E402

VOX = 20
KEEP = 6
GH = 2                                                # ghost cells of the Bloch faces (radius of the stencils)
PML, GAP = 480, 480                                   # absorbing layer; source / monitor to device
LAM = 1 / np.linspace(1 / 1700.0, 1 / 410.0, 40)     # nm, uniform in frequency
MIN_PPW = 3.5                                         # coarse cells per wavelength in the densest medium


def install(H_nm=1200, T_fs=100.0, period_nm=1800, lam=LAM):
    """Domain z in [-1080, H + 1080], device in [0, H], source at -480, monitor at H + 480."""
    cm.PERIOD_NM, cm.LAYER_NM, cm.T_PHYS_S = period_nm, H_nm, T_fs * 1e-15
    cm.LAMBDAS_NM = tuple(float(v) for v in lam)
    cm.Z_LO_NM, cm.Z_HI_NM = -(PML + 120 + GAP), H_nm + PML + 120 + GAP
    cm.SRC_Z_NM, cm.MON_Z_NM = -GAP, H_nm + GAP
    assert H_nm % 60 == 0 and period_nm % 60 == 0

    def grid_spec(dx):
        nz = (cm.Z_HI_NM - cm.Z_LO_NM) // dx
        z = cm.Z_LO_NM + dx * np.arange(nz + 1)
        at = lambda v: int(round((v - cm.Z_LO_NM) / dx))
        return dict(dx_nm=dx, nx=cm.PERIOD_NM // dx, nz=nz, z_nodes=z, k_src=at(cm.SRC_Z_NM), k_mon=at(cm.MON_Z_NM), pml=PML // dx,
                    m=dx // 10, plane_mat=np.ones(nz + 1, int), layer_planes=np.arange(nz + 1), k_slab=(at(0), at(H_nm)))
    cm.grid_spec = grid_spec


def pulse(t_s):
    """Gaussian pulse covering the wavelengths of common (amplitude exp(-1.5) at the band edges)."""
    f = 1e9 / np.array(cm.LAMBDAS_NM) * cm.C0
    f0, hw = 0.5 * (f.max() + f.min()), max(0.5 * (f.max() - f.min()), 0.12 * f.max())
    tau = math.sqrt(1.5) / (math.pi * hw)
    return np.exp(-((t_s - 4 * tau) / tau) ** 2) * np.cos(2 * np.pi * f0 * (t_s - 4 * tau))


_GHOST = r"""
// ghost cells of axis 0 (x) or 1 (y): thread (t, g, b p); (re, im)(ghost beyond the far face) = R(theta) (re, im)(first cells)
extern "C" __global__ void ghost(int axis, int B, int P, int n, const REAL* rot, REAL* a0, REAL* a1, REAL* a2, int p0, int p1, int p2) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, g = threadIdx.y, bp = blockIdx.z * blockDim.z + threadIdx.z;
    int m = n + 4;
    if (t >= m || bp >= B * P) return;
    if (axis == 0 && (t < 2 || t >= n + 2)) return;
    int b = bp / P, p = bp % P;
    int dst = g < 2 ? g : n + g, src = g < 2 ? n + g : g;          // 0, 1 <- n, n + 1;   n + 2, n + 3 <- 2, 3
    REAL c = rot[2 * b], s = g < 2 ? -rot[2 * b + 1] : rot[2 * b + 1];
    REAL* arr[3] = {a0, a1, a2};
    int pl[3] = {p0, p1, p2};
    for (int q = 0; q < 3; ++q) {
        if (p >= pl[q]) continue;
        REAL* re = arr[q] + ((long)b * pl[q] + p) * m * m;
        REAL* im = re + (long)B * pl[q] * m * m;
        long d = axis == 0 ? (long)t * m + dst : (long)dst * m + t, f = axis == 0 ? (long)t * m + src : (long)src * m + t;
        REAL u = re[f], v = im[f];
        re[d] = c * u - s * v; im[d] = s * u + c * v;
    }
}
"""
_MOD = {}


def _ghost_kernel(dtype):
    import cupy as cp
    if dtype not in _MOD:
        _MOD[dtype] = cp.RawModule(code=_GHOST.replace("REAL", "double" if dtype == torch.float64 else "float"), options=("--std=c++14",))
    return _MOD[dtype].get_function("ghost")


class _Run(torch.autograd.Function):
    """Checkpointed run with source profile and lateral damping; gradients for Sx, Sy, Sz, OD."""

    @staticmethod
    def forward(ctx, Sx, Sy, Sz, OD, cy, prof):
        S = [s.contiguous() for s in (Sx, Sy, Sz)]
        OD = None if OD is None else OD.contiguous()
        B = Sx.shape[0]
        st, buf = cy.new_state(B), cy.buffers(B)
        acc = torch.zeros((B, cy.dft.shape[1], 2, 2, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype)
        need, ck = any(ctx.needs_input_grad[:4]), []
        for n in range(cy.g.steps):
            if need and n % cy.chunk == 0:
                ck.append({k: v.clone() for k, v in st.items()})
            cy.gstep(st, n, S, OD, prof, acc, buf)
        cy.damp_exit(acc)
        ctx.S, ctx.OD, ctx.cy, ctx.prof, ctx.ck = S, OD, cy, prof, ck
        return acc

    @staticmethod
    def backward(ctx, G):
        cy, S, OD = ctx.cy, ctx.S, ctx.OD
        cy.active = None
        B, P = S[0].shape[0], cy.g.nz + 1
        z = lambda p: torch.empty((B, p, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype)
        A, buf, G = cu._Adjoint(cy, B, None, OD, None), cy.buffers(B), G.contiguous()
        dummy = torch.zeros_like(G)
        gs = [[z(P), z(P), z(P - 1)] for _ in range(cy.chunk)]
        for c in reversed(range(len(ctx.ck))):
            n0, n1 = c * cy.chunk, min((c + 1) * cy.chunk, cy.g.steps)
            st = ctx.ck[c]
            for n in range(n0, n1):
                cy.gstep(st, n, S, OD, ctx.prof, dummy, buf, gs[n - n0])
            for n in reversed(range(n0, n1)):
                cy.damp_fields(A.adj, "H")
                cy.refresh([A.adj[k] for k in ("Hx", "Hy", "Hz")])
                cy.drive(A.part1_gen(n, G))
                cy.damp_fields(A.adj, "E")
                cy.refresh([A.adj[k] for k in ("Ex", "Ey", "Ez")])
                cy.drive(A.part2_gen(n, S, None, gs[n - n0]))
            ctx.ck[c] = None
        for d in (*A.dS, A.dOD) if cy.theta is not None else ():     # full derivative on the interior cells, none on ghosts
            if d is not None:
                d[..., :GH].zero_(), d[..., -GH:].zero_(), d[..., :GH, :].zero_(), d[..., -GH:, :].zero_()
        return *A.dS, A.dOD, None, None


class Solver(cu.CudaYee):
    """dx_nm 60 (learned grid), 20 or 10 (references). sponge_nm > 0: absorbing lateral faces of that width."""

    def __init__(self, dx_nm, sponge_nm=0, dtype=torch.float32, device="cuda", chunk=32, stencils=None):
        f = stencils or json.load(open(CODE / ("k0n0_coarse_sin.json" if dx_nm == 60 else "k0n0_fine_sin.json")))[str(dx_nm)]
        yt.source_waveform = pulse
        sim = yt.Simulation(yt.Grid(dx_nm, f["dt"]), device, dtype)
        n = sim.g.steps
        x = (np.arange(n) + 1) / n                                        # cosine taper of the transform window
        tap = np.where(x < 0.6, 1.0, 0.5 * (1 + np.cos(np.pi * (x - 0.6) / 0.4)))
        sim.dft = sim.dft * torch.tensor(tap, device=device, dtype=dtype)[:, None, None]
        super().__init__(sim, f["k0"], f["n0"], chunk)
        self.dx, self.fit, self.damp = dx_nm, f, None
        if sponge_nm:
            self.damp = self._sponge(sponge_nm)
        self._e_ref, self.theta, self.n = None, None, self.nx

    # ---- Bloch faces
    def set_bloch(self, theta):
        """theta (B, 2): phase advance over the period along x and y, per sample; None: periodic real fields."""
        self.theta = None if theta is None else torch.as_tensor(theta, device=self.dev, dtype=torch.float64)
        self.nx = self.ny = self.n + (2 * GH if theta is not None else 0)
        if theta is not None:
            self._rot = [torch.stack([torch.cos(t), torch.sin(t)], 1).to(self.dtype).contiguous() for t in self.theta.unbind(1)]
            self._ghost = _ghost_kernel(self.dtype)

    def refresh(self, arrays):
        """Ghost cells of up to three arrays (2 B, planes, n + 4, n + 4): along x, then along y with the x ghosts (corners)."""
        if self.theta is None:
            return
        if self._stream is None or self._stream_ptr != torch.cuda.current_stream().cuda_stream:
            self._stream_ptr = torch.cuda.current_stream().cuda_stream
            self._stream = self.cp.cuda.ExternalStream(self._stream_ptr)
        a = list(arrays)
        B, m = a[0].shape[0] // 2, self.n + 2 * GH
        P = max(v.shape[1] for v in a)
        ptr = [np.uintp(v.data_ptr()) for v in a] + [np.int32(v.shape[1]) for v in a]
        for axis in (0, 1):
            self._ghost(((m + 31) // 32, 1, (B * P + 1) // 2), (32, 4, 2),
                        (np.int32(axis), np.int32(B), np.int32(P), np.int32(self.n), np.uintp(self._rot[axis].data_ptr()), *ptr), stream=self._stream)

    def drive(self, gen):
        for _, arrays in gen:
            self.refresh(arrays)

    def _pair(self, a):
        """Periodic material array with ghost cells, for the real and the imaginary run."""
        if self.theta is None or a is None:
            return a
        i = torch.arange(-GH, self.n + GH, device=a.device) % self.n
        a = a.index_select(-1, i).index_select(-2, i)
        return torch.cat([a, a])

    def _solve(self, Sx, Sy, Sz, OD, prof):
        """prof (B, 2, N, N), complex with Bloch faces."""
        self.active = None
        if self.theta is None:
            return self._c(_Run.apply(Sx, Sy, Sz, OD, self, prof.to(self.dtype)))
        prof = torch.cat([F.pad(p.to(self.dtype), (GH,) * 4) for p in (prof.real, prof.imag)])
        E = self._c(_Run.apply(*map(self._pair, (Sx, Sy, Sz, OD)), self, prof))[..., GH:-GH, GH:-GH]
        B = E.shape[0] // 2
        return E[:B] + 1j * E[B:]

    def _sponge(self, w):
        n, dx, dt = self.nx, self.dx, self.g.courant
        L = n * dx

        def prof(off):
            p = (np.arange(n) + off) * dx
            d = np.maximum(np.maximum(w - p, p - (L - w)), 0) / w
            return 6.0 * 4 / (w / dx) * d ** 3 * dt                        # int sigma dx = 6 -> exp(-12) round trip
        a = {0.0: prof(0.0), 0.5: prof(0.5)}
        mk = lambda ox, oy: torch.tensor(np.exp(-(a[oy][:, None] + a[ox][None, :])), device=self.dev, dtype=self.dtype)
        return dict(Ex=mk(.5, 0.), Ey=mk(0., .5), Ez=mk(0., 0.), Hx=mk(0., .5), Hy=mk(.5, 0.), Hz=mk(.5, .5))

    def damp_fields(self, st, which):
        if self.damp is not None:
            for c in "xyz":
                a = st[which + c]
                (a if self.theta is None else a[..., GH:-GH, GH:-GH]).mul_(self.damp[which + c])

    def damp_exit(self, acc):
        if self.damp is not None:
            (acc if self.theta is None else acc[..., GH:-GH, GH:-GH]).mul_(torch.stack([self.damp["Ex"], self.damp["Ey"]]))

    def gstep(self, st, n, S, OD, prof, acc, buf, keep=None):
        B, P, N, dt, spec = st["Ex"].shape[0], self.g.nz + 1, self.nx, float(self.g.courant), self.g.spec
        self.drive(self.e_half_gen(st, n, S, None, OD, None, keep or buf["g"], dt, 0.0, spec["k_mon"], acc, "x"))
        ks, w = spec["k_src"], float(self.wave[n])
        st["Ex"][:, ks].add_(prof[:, 0], alpha=w)
        st["Ey"][:, ks].add_(prof[:, 1], alpha=w)
        self.damp_fields(st, "E")
        self.refresh((st["Ex"], st["Ey"], st["Ez"]))                        # after the source and the absorber
        c = buf["c"]
        self._launch("f3", B, P, N, st["Ex"], st["Ey"], st["Ez"], st["Phx"], st["Phy"], self.bh, self.ah, *c)
        self.refresh(c)
        self._launch("f4", B, P, N, dt, st["Hx"], st["Hy"], st["Hz"], *c, self.wn, 0, *c)
        self.damp_fields(st, "H")
        self.refresh((st["Hx"], st["Hy"], st["Hz"]))

    # ---- runs: exit-plane DFT (B, F, 2, N, N)
    def run(self, T, prof):
        """Octant tensors T (B, P, 8, 6, N, N), source profiles (B, 2, N, N)."""
        Sx, Sy, Sz, _, OD = cu.plane_inputs(T)
        return self._solve(Sx, Sy, Sz, OD, prof)

    def run_reference(self, eps, prof):
        """Voxels eps (Z, n, n) on the 20 or 10 nm grid, exact tangential averages."""
        e = eps.to(self.dev, self.dtype)
        for d in range(3):
            e = e.repeat_interleave(2, d)
        k = [1 / tio2._edge_means(e, self.dx // 10, c)[None] for c in "xyz"]
        with torch.no_grad():
            return self._solve(*[v.sqrt() for v in k], None, prof)

    def _c(self, acc):
        return torch.complex(acc[:, :, 0], acc[:, :, 1])

    def e_ref(self, n_ref=cm.N_SIO2):
        """Spectrum of a unit uniform Ex source in homogeneous silica (normalization)."""
        if self._e_ref is None:
            one = torch.zeros(1, 2, self.n, self.n, device=self.dev, dtype=self.dtype)
            one[:, 0] = 1
            z = lambda p: torch.full((1, p, self.n, self.n), 1 / n_ref, device=self.dev, dtype=self.dtype)
            P, damp, theta = self.g.nz + 1, self.damp, self.theta
            self.damp = None
            self.set_bloch(None)
            with torch.no_grad():
                self._e_ref = self._c(_Run.apply(z(P), z(P), z(P - 1), None, self, one))[0, :, 0].mean((-1, -2))
            self.damp = damp
            self.set_bloch(theta)
        return self._e_ref

    def bloch_phase(self):
        """exp(i k x) at the Ex and Ey positions, (B, 2, N, N)."""
        i = torch.arange(self.n, device=self.dev, dtype=torch.float64)
        ph = [self.theta[:, 0, None, None] * (i + ox)[None, None, :] + self.theta[:, 1, None, None] * (i + oy)[None, :, None]
              for ox, oy in ((.5, 0.), (0., .5))]
        return torch.exp(1j * torch.stack(ph, 1) / self.n)

    def orders(self, E):
        """Diffraction orders (with Bloch faces: of wavevector k + G)."""
        if self.theta is not None:
            E = E * self.bloch_phase()[:, None].conj().to(E.dtype)
        o = mt.orders_native(E, self.dx) / self.e_ref()[None, :, None, None, None]
        return mt.crop_orders(o, 2 * KEEP + 1) if self.n > 2 * KEEP else o

    def profile(self, waves):
        """Source profile (2, N, N) of a sum of lateral plane waves [(mx, my, phase, ax, ay)], sampled at Ex and Ey."""
        n = self.n
        i = torch.arange(n, device=self.dev, dtype=torch.float64)
        out = torch.zeros(2, n, n, device=self.dev, dtype=torch.float64)
        for mx, my, ph, ax, ay in waves:
            for c, (ox, oy, a) in enumerate(((.5, 0., ax), (0., .5, ay))):
                out[c] += a * torch.cos(2 * math.pi * (mx * (i + ox)[None, :] + my * (i + oy)[:, None]) / n + ph)
        return out.to(self.dtype)


def octants(eps, P):
    """Octant tensors (anisotropic subpixel smoothing) (B, P, 8, 6, N, N) of permittivity voxels eps (B, 3 (P - 1), ny, n) on the 60 nm grid."""
    T = prep_cuda.classical(eps - 1, tio2._smoothed(eps, 0.5), P, 0, 2.0, 2.0, 1.0)[0]
    lo, hi = T[:, :1], T[:, -1:]                          # octants beyond the end planes: continue the medium
    return torch.cat([torch.cat([lo[:, :, :4], lo[:, :, :4]], 2), T[:, 1:-1], torch.cat([hi[:, :, 4:], hi[:, :, 4:]], 2)], 1)


def edge_kottke(eps):
    """Inverse permittivity of every 60 nm edge from the cell centred on it (anisotropic subpixel smoothing, diagonal entry)."""
    sm = F.pad(tio2._smoothed(eps, 0.5)[:, None], (0, 0, 0, 0, 1, 1), mode="replicate")[:, 0]
    c = sm[:, 1:-1]
    g = [0.5 * (c.roll(-1, 3) - c.roll(1, 3)), 0.5 * (c.roll(-1, 2) - c.roll(1, 2)), 0.5 * (sm[:, 2:] - sm[:, :-2])]
    f = torch.stack([eps, 1 / eps, *g], 1)
    f = F.pad(F.pad(f, (2, 2, 2, 2, 0, 0), mode="circular"), (0, 0, 0, 0, 2, 3), mode="replicate")
    al, ac = eps.new_tensor([0., 0, 1, 1, 1]) / 3, eps.new_tensor([.5, 1, 1, .5, 0]) / 3     # voxels -2..2 of node 3i
    out = []
    for c in range(3):
        w = [al if a == c else ac for a in range(3)]                                     # x, y, z weights
        k = (w[2][:, None, None] * w[1][None, :, None] * w[0][None, None, :])[None, None].expand(5, 1, 5, 5, 5)
        v = f if c < 2 else f[:, :, :-3]                                                  # Ez: half planes only
        m = F.conv3d(v, k, stride=3, groups=5)
        nn = m[:, 2:].square().sum(1)
        n2 = torch.where(nn > 1e-20, m[:, 2 + c].square() / nn.clamp_min(1e-20), torch.zeros_like(nn))
        out.append(n2 * m[:, 1] + (1 - n2) / m[:, 0])
    return out


def classical(eps, P):
    """Octant tensors rescaled by a congruence (positive definite) so that the assembled diagonal of every edge is the
    smoothed value of its own cell: second order at interfaces on node planes, where the octants alone average 1 / eps."""
    T = octants(eps, P)
    ax, ay, az = [(a / b).sqrt() for a, b in zip(edge_kottke(eps), yt.oct_diagonals(T))]
    X, Y = (ax, ax.roll(1, 3)), (ay, ay.roll(1, 2))
    Z = (torch.cat([az, az[:, -1:]], 1), torch.cat([az[:, :1], az], 1))
    A = torch.stack([torch.stack([X[o & 1] ** 2, Y[o >> 1 & 1] ** 2, Z[o >> 2] ** 2, X[o & 1] * Y[o >> 1 & 1], X[o & 1] * Z[o >> 2],
                                  Y[o >> 1 & 1] * Z[o >> 2]], 2) for o in range(8)], 2)
    T = (T * A).contiguous()
    return prep_cuda.corrected(T, torch.zeros_like(T))                     # eigenvalues capped at vacuum


def rel_error(o, t, n_hi):
    """Relative error (B, F) over the orders propagating in air and the validity mask of the wavelengths (B, F)."""
    lam = torch.tensor(cm.LAMBDAS_NM, device=o.device)
    m = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 60, cm.LAMBDAS_NM)), 2 * KEEP + 1).numpy()
    return mt.rel_error(o, t, m), lam[None] >= MIN_PPW * 60 * torch.as_tensor(n_hi, device=o.device)[:, None]
