"""D4-symmetric layered metalens beyond one GPU: the quarter of the cell (d4_yee) cut into y strips, one strip per
process (torchrun, NCCL point-to-point) or all strips in one process (--virtual S, checked against the undivided
quarter with --check).

Same design as design_lens_d4.py: K layers of equal thickness (H / K), every layer a D4-symmetric freeform pattern,
latent on 20 nm voxels -> Gaussian filter (sigma = half the minimum feature) -> sigmoid -> tanh projection -> disk
mask -> extrusion through the layer -> classical tensors + closure -> quarter solver -> isolated-aperture
Rayleigh-Sommerfeld focus -> soft minimum over the wavelengths; schedule of the voxel-lens study (beta 2 for 40
iterations, then +3 % per iteration up to --beta-max; Adam with lr min(lr, 0.1 / beta); the binary design is evaluated
every --eval-every iterations and the best binary iterate is kept).

Distribution: rank s owns the strip of quarter node rows [r0, r1) (d4_yee.quarter_rows) and the latent of its voxel
rows [3 r0, min(3 r1, Lq)), all columns. The latent is the full quarter latent q kept mirror-symmetric (q = q^T):
its gradient is symmetrized (g + g^T - diag g, a distributed transpose), which is the gradient of the octant latent
of design_lens_d4. The filter and the preprocessing read halo rows from the neighbours (mirror images at the quarter
edges) and run in row chunks recomputed in the backward pass. The focal field is linear in the exit field: per
wavelength, the band-limited Rayleigh-Sommerfeld sum of lens_eval equals sum(E_q * W_q) over the quarter with fixed
weights W_q (computed once from the full-cell kernel by FFTs and folded onto the quarter), so every strip reduces its
own rows and one all-reduce of F complex numbers gives the focal fields.

usage: torchrun --nproc_per_node 8 design_lens_d4_dist.py CLOSURE.pt OUT --layers 16 --diam-um 500 --focal-um 12500
       python design_lens_d4_dist.py CLOSURE.pt OUT --virtual 3 --diam-um 6 --focal-um 9 --margin-um 1 --check"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("closure")
ap.add_argument("out")
ap.add_argument("--material", default="sin", choices=("sin", "tio2"))
ap.add_argument("--layers", type=int, default=16)
ap.add_argument("--H", type=int, default=3840)
ap.add_argument("--min-feature-nm", type=float, default=102.0)
ap.add_argument("--diam-um", type=float, default=500)
ap.add_argument("--margin-um", type=float, default=2.0)
ap.add_argument("--focal-um", type=float, default=12500)
ap.add_argument("--T-fs", type=float, default=None, help="default: 130 (sin), 60 (tio2)")
ap.add_argument("--steps", type=int, default=350)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--beta-max", type=float, default=4096.0)
ap.add_argument("--eval-every", type=int, default=10)
ap.add_argument("--lam", default=",".join(str(v) for v in range(420, 671, 5)), help="design wavelengths (nm)")
ap.add_argument("--trace", default="auto", help="interface record: auto, device or cpu")
ap.add_argument("--segments", type=int, default=1, help="segmented interface record (cuda_yee.RevRun)")
ap.add_argument("--prep-chunk", type=int, default=32, help="coarse rows per preprocessing chunk")
ap.add_argument("--prep-cols", type=int, default=1024, help="coarse columns per preprocessing chunk")
ap.add_argument("--virtual", type=int, default=0, help="strips in this process (no torchrun)")
ap.add_argument("--check", action="store_true", help="first gradient against the undivided quarter (--virtual)")
ap.add_argument("--no-closure", action="store_true")
ap.add_argument("--init-full", action="store_true", help="random latent of the whole octant on every rank, as "
                                                          "design_lens_d4 (small designs; --virtual always does this)")
ap.add_argument("--filt-sigmas", type=float, default=6.0, help="filter margin in sigma (design_lens_d4: 4; the FFT "
                                                                 "filter wraps around a chunk: exp(-m^2 / 2) leaks)")
ap.add_argument("--fp64", action="store_true", help="solver, preprocessing and latent in float64 (checks)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if a.T_fs is None:
    a.T_fs = 130.0 if a.material == "sin" else 60.0
assert a.H % (60 * a.layers) == 0, "layer thickness must be a multiple of 60 nm (coarse node planes)"
world = a.virtual if a.virtual else int(os.environ.get("WORLD_SIZE", "1"))
L_nm = int(math.ceil((a.diam_um + 2 * a.margin_um) * 1000 / 120)) * 120          # N even: centre on a node plane
os.environ["LH_PERIOD_NM"] = str(L_nm)
os.environ["LH_LAMBDAS_NM"] = a.lam
env_h = "LH_TIO2_H" if a.material == "tio2" else "LH_SIN_H"
os.environ[env_h], os.environ[env_h.replace("_H", "_T_FS")] = str(a.H), str(a.T_fs)

import torch  # noqa: E402
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))                 # before any CUDA use of the imports
from torch.utils.checkpoint import checkpoint  # noqa: E402

mat = importlib.import_module(a.material)
mat.install(a.H, a.T_fs)
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import d4_yee as d4  # noqa: E402
import dist_yee as dy  # noqa: E402
import lens_eval as le  # noqa: E402
import yee3d_torch as yt  # noqa: E402

tt = importlib.import_module("train_tio2" if a.material == "tio2" else "train_sin")
DT = torch.float64 if a.fp64 else torch.float32


class Prep:
    """classical() and eps_inf of the material (what tt.solver_inputs needs), without whole-grid work."""

    def __init__(self, eps_inf, P):
        self.eps_inf, self.P = eps_inf, P

    def classical(self, rho):
        if a.material == "sin":
            return mat.coarse_classical_fast(rho, self.eps_inf, self.P)
        return mat.coarse_classical_fast(rho, a.H, self.eps_inf, self.P)


def coarse_setup():
    if a.material == "sin":
        fit = json.load(open(Path(__file__).with_name("k0n0_coarse_sin.json")))["60"]
        dt = fit["dt"]
    else:
        import train_closure as tc
        fit = json.load(open(Path(__file__).with_name("k0n0_coarse_tio2.json")))["60"]
        dt = tc.COURANT
    eps_inf, coef, _ = mat.fit_poles(tt.DX, dt)

    def make_cy(dev, n_lat=None):
        cy = cu.CudaYee(yt.Simulation(yt.Grid(tt.DX, dt, n_lat), dev, dtype=DT), fit["k0"], fit["n0"])
        cy.set_poles(coef, fit["m"])
        return cy
    return make_cy, eps_inf


def octant_to_quarter(o):
    """As design_lens_d4: the quarter of a D4-symmetric latent from the octant x >= y."""
    return torch.where(torch.ones_like(o[0], dtype=torch.bool).triu()[None], o, o.transpose(-1, -2))


if __name__ == "__main__":
    if a.virtual:
        comm, sids, rank, dev = dy.LocalComm(), list(range(world)), 0, "cuda"
    else:
        import torch.distributed as dist
        dist.init_process_group(os.environ.get("LH_DIST_BACKEND", "nccl"))
        rank = dist.get_rank()
        dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
        comm, sids = dy.NcclComm(), [rank]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    N = L_nm // 60
    Nq, Lq, Z = N // 2, 3 * (N // 2), a.H // 20
    zl, K = Z // a.layers, a.layers
    HC, HCV = dy.HC, 3 * dy.HC                                            # coarse / voxel halo of the preprocessing
    sigma = a.min_feature_nm / 2 / 20                                     # Gaussian sigma (voxels): half the minimum feature
    FILT = int(math.ceil(a.filt_sigmas * sigma)) + 2                      # filter halo
    HV = HCV + FILT                                                       # latent halo rows
    make_cy, eps_inf = coarse_setup()
    d4s = d4.D4Strips(comm, [make_cy(dev) for _ in sids], Nq, sids, world)
    P = d4s.cys[0].g.nz + 1
    prep = Prep(eps_inf, P)
    act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
    all_rows = [d4.quarter_rows(Nq, world, s) for s in range(world)]
    vrows = [(3 * r0, min(3 * r1, Lq)) for r0, r1 in all_rows]           # latent voxel rows of every strip
    assert all(v1 - v0 >= HV + 3 for v0, v1 in vrows) or a.virtual, "strips too thin for the latent halo"
    net = None
    if not a.no_closure:
        ar = json.load(open(Path(a.closure).with_name("args.json")))
        net = tt.ClosureTiO2(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
        net.load_state_dict(torch.load(a.closure, map_location=dev))
        net = net.to(DT)
        for p_ in net.parameters():
            p_.requires_grad_(False)
    li = list(range(len(cm.LAMBDAS_NM)))
    L_um, R_um = L_nm * 1e-3, a.diam_um / 2
    dz = le.focal_dz(a.focal_um)

    # all-silica normalization on a laterally uniform 8 x 8 cell (the incident field does not depend on the period)
    with torch.no_grad():
        cy8 = make_cy(dev, 8)
        Wz = [torch.zeros(1, P, 8, 8, device=dev, dtype=DT), torch.zeros(1, P, 8, 8, device=dev, dtype=DT),
              torch.zeros(1, P - 1, 8, 8, device=dev, dtype=DT)]
        e_ref = cu.run(cy8, tt.vol_iso(P, 8, dev).to(DT), W=Wz)[0, :, 0].mean((-1, -2))
        del cy8

    def ideal(lam_um):
        """Focal intensity of the ideal lens: lens_eval's sum up to 100 um, else its closed form (the integrand of
        the ideal lens has no phase: n_sub |1 - dz / R' - i k dz ln(R' / dz)|^2, R' = sqrt(R^2 + dz^2))."""
        if a.diam_um <= 100:
            return le.ideal_intensity(a.diam_um, a.focal_um, lam_um)
        Rp, k = math.hypot(R_um, dz), 2 * math.pi / lam_um
        return cm.N_SIO2 * abs(complex(1 - dz / Rp, -k * dz * math.log(Rp / dz))) ** 2

    I_ideal = torch.tensor([ideal(cm.LAMBDAS_NM[l] * 1e-3) for l in li], device=dev, dtype=torch.float64)

    def focal_weights():
        """W_q (F, nyl, Nq + 1) complex64 of every local strip: sum(E_q W_q) over the quarter's Ex = the band-limited
        Rayleigh-Sommerfeld focal field of lens_eval (pupil_field . orders) of the unfolded exit field."""
        k32 = le.kvec(N, L_um, dev)
        k64 = (torch.fft.fftfreq(N, 1.0 / N, device=dev, dtype=torch.float64) * 2 * math.pi / L_um)
        px = torch.exp(1j * k64 * (0.5 * L_um / N)) * torch.exp(-1j * k64 * 0.5 * 0.06)       # sh (x part) . Ex shift
        py = torch.exp(1j * k64 * (0.5 * L_um / N))
        ix, sx = d4._unfold_idx(N, Nq, 1, 0, dev)                                           # Ex: x half, even
        iy, sy = d4._unfold_idx(N, Nq, 0, 0, dev)
        out = [[] for _ in sids]
        for l in li:
            lam = cm.LAMBDAS_NM[l] * 1e-3
            keep = (k32[None, :] ** 2 + k32[:, None] ** 2) < (2 * math.pi / lam) ** 2        # as lens_eval (float32)
            w = le.rs_kernel(N, L_um, lam, dz, R_um, dev, torch.complex128)
            V = torch.fft.ifft2(w)
            del w
            V *= px[None, :]
            V *= py[:, None]
            V *= keep
            Wf = torch.fft.fft2(V)
            del V
            T = torch.zeros(N, Nq + 1, dtype=Wf.dtype, device=dev).index_add_(1, ix, Wf * sx)
            del Wf
            Wq = torch.zeros(Nq + 1, Nq + 1, dtype=T.dtype, device=dev).index_add_(0, iy, T * sy[:, None])
            for i, (r0, r1) in enumerate(d4s.rows):
                out[i].append(Wq[r0:r1].to(torch.complex64 if DT == torch.float32 else torch.complex128))
        return [torch.stack(o) for o in out]

    Wq = focal_weights()
    xv = (torch.arange(Lq, device=dev) + 0.5) * 0.02                     # quarter voxel centres from the lens axis
    refl = lambda v: torch.where(v >= Lq, 2 * Lq - 1 - v, torch.where(v < 0, -v - 1, v))

    def density(lat, vrow0, beta, x0=0, x1=None):
        """lat (K, rows, Lq): mirror-extended latent rows vrow0 .. vrow0 + rows -> densities (K, rows - 2 FILT,
        3 (x1 - x0) + 2 HCV) of the voxel rows vrow0 + FILT .. and the voxel columns 3 x0 - HCV .. 3 x1 + HCV (node
        columns x0 .. x1 - 1 with the preprocessing halo); the chain of design_lens_d4."""
        x1 = Nq + 1 if x1 is None else x1
        t = lat.index_select(-1, refl(torch.arange(3 * x0 - HV, 3 * x1 + HV, device=dev)))
        x = torch.sigmoid(cm._periodic_gauss(t, sigma))[..., FILT:-FILT, FILT:-FILT]
        rho = (math.tanh(beta * 0.5) + torch.tanh(beta * (x - 0.5))) / (2 * math.tanh(beta * 0.5))
        rows = refl(torch.arange(vrow0 + FILT, vrow0 + lat.shape[1] - FILT, device=dev))
        cols = refl(torch.arange(3 * x0 - HCV, 3 * x1 + HCV, device=dev))
        return rho * (torch.hypot(xv[cols][None, :], xv[rows][:, None]) <= R_um).to(rho.dtype)

    def chunk_inputs(lat, vrow0, beta, binary, x0=0, x1=None):
        """Solver inputs (Sx, Sy, Sz, OD, Wx, Wy, Wz) of the node rows (vrow0 + HV) / 3 .. and node columns
        x0 .. x1 - 1 of a latent chunk."""
        x1 = Nq + 1 if x1 is None else x1
        rho = density(lat, vrow0, beta, x0, x1)
        if binary:
            rho = (rho > 0.5).to(rho.dtype)
        Sx, Sy, Sz, OD, *W = tt.solver_inputs(prep, net, rho.repeat_interleave(zl, 0)[None])
        n = (lat.shape[1] - 2 * HV) // 3
        return tuple(t[..., HC:HC + n, HC:HC + x1 - x0] for t in (Sx, Sy, Sz, OD, *W))

    # ---- latent: the quarter latent q (symmetric), rows of every local strip
    def full_from_octant():
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        return octant_to_quarter(torch.zeros(K, Lq, Lq, device=dev).normal_(0, 0.1, generator=gen).to(DT))

    if a.virtual or a.init_full:
        q0 = full_from_octant()
        qs = [q0[:, vrows[s][0]:vrows[s][1]].clone() for s in sids]
        del q0
    else:
        v0, v1 = vrows[rank]
        gen = torch.Generator(device=dev).manual_seed(a.seed * 100003 + rank)
        qs = [dy.symmetric_rows(torch.zeros(K, v1 - v0, Lq, device=dev).normal_(0, 0.1, generator=gen).to(DT), comm, vrows)]
    qs = [q.requires_grad_(True) for q in qs]
    opt = torch.optim.Adam(qs, lr=a.lr)

    def strip_latent(i):
        """Latent rows 3 r0 - HV .. 3 r1 + HV of local strip i (mirror images beyond the quarter)."""
        r0, r1 = d4s.rows[i]
        if a.virtual:
            q = torch.cat(qs, 1)
            return q.index_select(1, refl(torch.arange(3 * r0 - HV, 3 * r1 + HV, device=dev)))
        v0, v1 = vrows[rank]
        return dy.mirror_halo(qs[0], comm, HV, 3 * r1 + HV - v1)

    stash = {}
    tm = dict(prep=0.0, solve=0.0, t=0.0)

    def build_inputs(beta, binary=False):
        """Solver inputs of every local strip from the latent (chunked preprocessing, recomputed in the backward)."""
        inputs = []
        for i in range(len(sids)):
            r0, r1 = d4s.rows[i]
            ext = strip_latent(i)
            parts = []
            for c0 in range(r0, r1, a.prep_chunk):
                c1 = min(c0 + a.prep_chunk, r1)
                sub = ext[:, 3 * (c0 - r0):3 * (c1 - r0) + 2 * HV]
                blocks = []
                for x0 in range(0, Nq + 1, a.prep_cols):
                    f = lambda s_, v=3 * c0 - HV, x0=x0, x1=min(x0 + a.prep_cols, Nq + 1): chunk_inputs(s_, v, beta, binary, x0, x1)
                    blocks.append(checkpoint(f, sub, use_reentrant=False) if torch.is_grad_enabled() else f(sub))
                parts.append(tuple(torch.cat([b[k] for b in blocks], -1) for k in range(7)))
                del blocks
            Sx, Sy, Sz, OD, Wx, Wy, Wz = [torch.cat([p[k] for p in parts], -2) for k in range(7)]
            del parts
            inputs.append((Sx, Sy, Sz, OD, (Wx, Wy, Wz)))
        return inputs

    def model(beta, binary=False):
        """(soft-min focal efficiency, per-wavelength efficiencies) of the current latent."""
        tm["t"] = time.time()
        inputs = build_inputs(beta, binary)
        if a.check and not binary and torch.is_grad_enabled():
            stash["inputs"] = [[t.detach() for t in (Sx, Sy, Sz, OD, *W)] for Sx, Sy, Sz, OD, W in inputs]
        torch.cuda.synchronize()
        tm["prep"] += time.time() - tm["t"]
        tm["t"] = time.time()
        Es = d4.run_quarter_strips(d4s, inputs, trace=a.trace, active=act, segments=a.segments)
        torch.cuda.synchronize()
        tm["solve"] += time.time() - tm["t"]
        del inputs
        s = sum((E[0, :, 0] * W).sum((-1, -2)) for E, W in zip(Es, Wq))
        if not a.virtual:
            sg = torch.view_as_real(s.detach()).clone()
            dist.all_reduce(sg)
            s = s + (torch.view_as_complex(sg) - s.detach())               # value of all ranks, gradient of mine
        foms = (s.to(torch.complex128) / e_ref.to(torch.complex128)).abs() ** 2 / I_ideal
        return -torch.logsumexp(-foms / 0.02, 0) * 0.02, foms

    def symmetrize_grads():
        """q's gradient -> g + g^T - diag(g): the octant latent's gradient on both triangles."""
        if a.virtual:
            g = torch.cat([q.grad for q in qs], 1)
            gs = g + g.transpose(1, 2) - torch.diag_embed(torch.diagonal(g, dim1=1, dim2=2))
            for q, (v0, v1) in zip(qs, vrows):
                q.grad = gs[:, v0:v1].contiguous()
            return
        qs[0].grad = dy.symmetrized_grad_rows(qs[0].grad, comm, vrows)

    def binary_rows():
        """Binary layer patterns (K, v1 - v0, Lq) uint8 of the local strips' own latent rows (at beta 64)."""
        res = []
        with torch.no_grad():
            for i in range(len(sids)):
                r0, r1 = d4s.rows[i]
                v0, v1 = vrows[sids[i]]
                ext = strip_latent(i)                                     # rows 3 r0 - HV ..
                rows = []
                for c0 in range(v0, v1, 96):
                    c1 = min(c0 + 96, v1)
                    sub = ext[:, c0 - (3 * r0 - HV) - FILT:c1 - (3 * r0 - HV) + FILT]
                    rho = density(sub, c0 - FILT, 64.0)[..., HCV:HCV + Lq]
                    rows.append((rho > 0.5).to(torch.uint8))
                res.append(torch.cat(rows, 1).cpu())
        return res

    def save_best(it, beta, fbm, fb):
        payload = [dict(q=q.detach().cpu(), binary=b, vrows=vrows[s], it=it, beta=beta, fom=fbm)
                   for q, b, s in zip(qs, binary_rows(), sids)]
        for p_, s in zip(payload, sids):
            torch.save(p_, out / f"design_r{s}.pt")
        if a.virtual and Lq * Lq * Z <= 2e9:                              # also in the format of design_lens_d4
            qb = torch.cat([p_["binary"] for p_ in payload], 1)
            theta = torch.cat([p_["q"] for p_ in payload], 1)
            torch.save(dict(theta=theta, quarter_binary=qb.repeat_interleave(zl, 0)[None]), out / "design.pt")

    hist, t0, beta = [], time.time(), 2.0
    best = dict(fom=-math.inf)
    tell = (lambda *x: print(*x, flush=True)) if rank == 0 else (lambda *x: None)
    tell(f"quarter {Nq + 1}x{Nq + 1}x{P} coarse cells in {world} strips {[r1 - r0 for r0, r1 in all_rows]}, "
         f"{d4s.cys[0].g.steps} steps, {len(li)} wavelengths, {K} layers x {a.H // K} nm, f {a.focal_um} um")
    for it in range(a.steps):
        if it >= 40:
            beta = min(beta * 1.03, a.beta_max)
        for g_ in opt.param_groups:
            g_["lr"] = min(a.lr, 0.1 / beta)
        ev, fbm = it % a.eval_every == 0 or it == a.steps - 1, None
        if ev:                                                            # binary iterate
            with torch.no_grad():
                fbm_t, fb = model(beta, binary=True)
                fbm = float(fbm_t)
            if fbm > best["fom"]:
                best = dict(fom=fbm, it=it, beta=beta, per_lambda=[round(float(v), 4) for v in fb])
                save_best(it, beta, fbm, fb)
        opt.zero_grad()
        fom, foms = model(beta)
        tb = time.time()
        (-fom).backward()
        symmetrize_grads()
        torch.cuda.synchronize()
        tm_bwd = time.time() - tb
        if a.check and it == 0 and a.virtual:                             # the undivided quarter (design_lens_d4)
            g_strips = torch.cat([q.grad for q in qs], 1)
            theta = torch.cat([q.detach() for q in qs], 1).clone().requires_grad_(True)

            def mirror_pad(x, h):
                x = torch.cat([x[..., :, :h].flip(-1), x, x[..., :, -h:].flip(-1)], -1)
                return torch.cat([x[..., :h, :].flip(-2), x, x[..., -h:, :].flip(-2)], -2)
            F4 = int(math.ceil(4 * sigma)) + 2                                 # design_lens_d4.quarter_voxels
            t = mirror_pad(octant_to_quarter(theta), F4 + HCV)
            x = torch.sigmoid(cm._periodic_gauss(t, sigma))[..., F4:-F4, F4:-F4]
            rho = (math.tanh(beta * 0.5) + torch.tanh(beta * (x - 0.5))) / (2 * math.tanh(beta * 0.5))
            rho = rho * mirror_pad((torch.hypot(xv[None, :], xv[:, None]) <= R_um).float()[None], HCV)
            Sx, Sy, Sz, OD, *W = tt.solver_inputs(prep, net, rho.repeat_interleave(zl, 0)[None])
            cs = slice(HC, HC + Nq + 1)
            Sx, Sy, Sz, OD, *W = [u[..., cs, cs] for u in (Sx, Sy, Sz, OD, *W)]
            cyq = d4.quarter_cy(make_cy(dev), Nq)
            si = [torch.cat([st[k] for st in stash["inputs"]], -2) for k in range(7)]
            tell("check: strip inputs vs the quarter's, max rel per input:",
                 " ".join(f"{float((u - v.detach()).abs().max() / v.detach().abs().max()):.1e}" for u, v in zip(si, (Sx, Sy, Sz, OD, *W))))
            Eq = d4.run_quarter(cyq, Nq, Sx, Sy, Sz, OD, W, trace=a.trace, active=act)[0]
            with torch.no_grad():
                sw = (Eq[:, 0] * torch.cat(Wq, -2)).sum((-1, -2))
                fw = (sw.to(torch.complex128) / e_ref.to(torch.complex128)).abs() ** 2 / I_ideal
            with torch.no_grad():                                          # normalization of design_lens_d4 (whole cell)
                cyF = make_cy(dev)
                WzF = [torch.zeros(1, P, N, N, device=dev, dtype=DT), torch.zeros(1, P, N, N, device=dev, dtype=DT),
                       torch.zeros(1, P - 1, N, N, device=dev, dtype=DT)]
                e_full = cu.run(cyF, tt.vol_iso(P, N, dev).to(DT), W=WzF)[0, :, 0].mean((-1, -2))
                tell(f"check: e_ref on 8 x 8 vs the whole cell: max rel {float(((e_ref - e_full) / e_full).abs().max()):.2e}")
                del cyF, WzF
            E = d4.unfold_exit(Eq[None])[0]
            c = le.orders(E, 0.06, L_um) / e_ref[:, None, None, None]
            f1 = le.fom_from_orders(c, torch.ones(len(li), device=dev), li, a.diam_um, a.focal_um, L_um)
            tell(f"check: focal weights vs lens_eval on the quarter's field: max rel {float(((fw - f1) / f1).abs().max()):.2e}")
            (torch.logsumexp(-f1 / 0.02, 0) * 0.02).backward()
            up = torch.ones(Lq, Lq, device=dev, dtype=torch.bool).triu()
            rel = float((g_strips - theta.grad)[:, up].abs().max() / theta.grad[:, up].abs().max())
            th2 = theta.detach().clone().requires_grad_(True)                # (b) one chunk of the dist chain
            ext = octant_to_quarter(th2).index_select(1, refl(torch.arange(-HV, 3 * (Nq + 1) + HV, device=dev)))
            ci = chunk_inputs(ext, -HV, beta, False)
            Eq2 = d4.run_quarter(d4.quarter_cy(make_cy(dev), Nq), Nq, *ci[:4], list(ci[4:]), trace=a.trace, active=act)[0]
            s2 = (Eq2[:, 0] * torch.cat(Wq, -2)).sum((-1, -2))
            f2 = (s2.to(torch.complex128) / e_ref.to(torch.complex128)).abs() ** 2 / I_ideal
            (torch.logsumexp(-f2 / 0.02, 0) * 0.02).backward()
            rel2 = float((g_strips - th2.grad)[:, up].abs().max() / th2.grad[:, up].abs().max())
            tell(f"check: (b) undivided quarter, same chain as one chunk: foms max rel {float(((foms - f2) / f2).abs().max()):.2e}"
                 f"  gradient (octant) rel. max diff {rel2:.2e}")
            th3 = (theta.detach() * (1 + 1e-7 * torch.randn(theta.shape, device=dev, dtype=DT, generator=torch.Generator(device=dev).manual_seed(5))))
            th3 = (0.5 * (th3 + th3.transpose(1, 2))).requires_grad_(True)    # noise floor: the undivided quarter at a
            ext = octant_to_quarter(th3).index_select(1, refl(torch.arange(-HV, 3 * (Nq + 1) + HV, device=dev)))
            ci = chunk_inputs(ext, -HV, beta, False)                            # latent perturbed by 1e-7 (fp32 rounding)
            Eq3 = d4.run_quarter(d4.quarter_cy(make_cy(dev), Nq), Nq, *ci[:4], list(ci[4:]), trace=a.trace, active=act)[0]
            s3 = (Eq3[:, 0] * torch.cat(Wq, -2)).sum((-1, -2))
            f3 = (s3.to(torch.complex128) / e_ref.to(torch.complex128)).abs() ** 2 / I_ideal
            (torch.logsumexp(-f3 / 0.02, 0) * 0.02).backward()
            rel3 = float((th3.grad - th2.grad)[:, up].abs().max() / th2.grad[:, up].abs().max())
            tell(f"check: noise floor (undivided quarter, latent x (1 + 1e-7 noise)): gradient rel. max diff {rel3:.2e}")
            # the preprocessing alone: a random linear functional of the inputs, strips (chunks) vs one chunk
            gR = torch.Generator(device=dev).manual_seed(7)
            ci1 = chunk_inputs(octant_to_quarter(th2).index_select(1, refl(torch.arange(-HV, 3 * (Nq + 1) + HV, device=dev))),
                               -HV, beta, False)
            Rr = [torch.randn(t.shape, device=dev, dtype=DT, generator=gR) for t in ci1]
            th2.grad = None
            sum((t * r_).sum() for t, r_ in zip(ci1, Rr)).backward()
            for q in qs:
                q.grad = None
            ins = build_inputs(beta)
            tot = 0
            for (Sx_, Sy_, Sz_, OD_, W_), (r0, r1) in zip(ins, d4s.rows):
                tot = tot + sum((t * r_[..., r0:r1, :]).sum() for t, r_ in zip((Sx_, Sy_, Sz_, OD_, *W_), Rr))
            tot.backward()
            symmetrize_grads()
            gp = torch.cat([q.grad for q in qs], 1)
            tell("check: preprocessing alone, strips vs one chunk: inputs max rel",
                 " ".join(f"{float((torch.cat([i_[k] if k < 4 else i_[4][k - 4] for i_ in ins], -2) - c_).abs().max() / c_.abs().max()):.1e}"
                          for k, c_ in enumerate(ci1)),
                 f"| gradient of a random functional rel. max diff {float((gp - th2.grad)[:, up].abs().max() / th2.grad[:, up].abs().max()):.2e}")
            dOD = (torch.cat([i_[3] for i_ in ins], -2) - ci1[3]).abs()
            loc = [int(v) for v in torch.unravel_index(torch.argmax(dOD), dOD.shape)]
            tell(f"check: OD max diff at (b, plane, channel, row, col) {loc} of {list(dOD.shape)}; row profile of the max:",
                 [f"{float(v):.0e}" for v in dOD.amax((0, 1, 2, 4))], "col profile:", [f"{float(v):.0e}" for v in dOD.amax((0, 1, 2, 3))],
                 "plane profile:", [f"{float(v):.0e}" for v in dOD.amax((0, 2, 3, 4))])
            for q, gq in zip(qs, torch.split(g_strips, [v1 - v0 for v0, v1 in vrows], 1)):
                q.grad = gq.contiguous()                                       # restore the design gradient
            tell(f"check: strips foms {[round(float(v), 6) for v in foms[:5]]}...\n"
                 f"       quarter foms {[round(float(v), 6) for v in f1[:5]]}...  max rel {float(((foms - f1) / f1).abs().max()):.2e}\n"
                 f"       gradient (octant) rel. max diff {rel:.2e}  [(a) design_lens_d4's chain, filter margin 4 sigma]")
            del cyq, theta
        opt.step()
        hist.append(dict(it=it, beta=beta, fom=float(fom.detach()), per_lambda=[round(float(v), 4) for v in foms.detach()],
                         binary_fom=fbm, sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                         sec_prep=round(tm["prep"], 2), sec_solve=round(tm["solve"], 2), sec_backward=round(tm_bwd, 2)))
        tm.update(prep=0.0, solve=0.0)
        tell({k: v for k, v in hist[-1].items() if k != "per_lambda"})
        if rank == 0 and (it + 1) % 25 == 0:
            json.dump(dict(args=vars(a), L_nm=L_nm, world=world, history=hist, best_binary=best), open(out / "history.json", "w"), indent=1)
    if rank == 0:
        json.dump(dict(args=vars(a), L_nm=L_nm, world=world, history=hist, best_binary=best, total_sec=time.time() - t0),
                  open(out / "history.json", "w"), indent=1)
