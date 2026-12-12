"""Volumetric TiO2 metalens on the learned 60 nm grid with the domain cut into y strips (dist_yee), for apertures
beyond one GPU: one strip per process (torchrun, NCCL point-to-point; NVLink within a node, InfiniBand across nodes),
or all strips in one process (--virtual S) to check the decomposition on one GPU against design_lens_tio2.

Same design chain, physics and objective as design_lens_tio2: latent on 20 nm design voxels -> 40 nm Gaussian filter
-> sigmoid -> tanh projection -> disk mask -> classical tensors + closure (recomputed in the backward pass) ->
strip solver with ghost-row exchanges -> exit plane gathered on rank 0 -> isolated-aperture Rayleigh-Sommerfeld focus
-> soft minimum over the wavelengths; its gradient is scattered back to the strips. Each rank keeps the latent of its
own rows (and its Adam state); the filter and the preprocessing read halo rows from the neighbours, whose gradients
travel back to their owners.

usage: torchrun --nproc_per_node 8 design_lens_dist.py CLOSURE.pt OUT --diam-um 300 --focal-um 450
       python design_lens_dist.py CLOSURE.pt OUT --virtual 4 --diam-um 6 --focal-um 9 --margin-um 1 [--check]"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("closure")
ap.add_argument("out")
ap.add_argument("--diam-um", type=float, default=20)
ap.add_argument("--margin-um", type=float, default=2.0)
ap.add_argument("--focal-um", type=float, default=30)
ap.add_argument("--H", type=int, default=1200)
ap.add_argument("--T-fs", type=float, default=60.0)
ap.add_argument("--zvox", type=int, default=3)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--lam", default="420,450,470,510,540,570,600,635,670")
ap.add_argument("--trace", default="auto", help="interface record: auto, device or cpu")
ap.add_argument("--segments", type=int, default=1, help="segmented interface record (cuda_yee.RevRun)")
ap.add_argument("--prep-chunk", type=int, default=32, help="coarse rows per preprocessing chunk")
ap.add_argument("--virtual", type=int, default=0, help="strips in this process (no torchrun)")
ap.add_argument("--check", action="store_true", help="compare the first gradient with the single-domain design")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
world = a.virtual if a.virtual else int(os.environ.get("WORLD_SIZE", "1"))
# grid rows divisible by the number of strips, period a multiple of 120 nm
step = 2 * world // math.gcd(2, world)
N = int(math.ceil((a.diam_um + 2 * a.margin_um) * 1000 / 60 / step)) * step
L_nm = 60 * N
os.environ["LH_PERIOD_NM"] = str(L_nm)
os.environ["LH_LAMBDAS_NM"] = a.lam
os.environ["LH_TIO2_H"], os.environ["LH_TIO2_T_FS"] = str(a.H), str(a.T_fs)

import torch  # noqa: E402
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))                 # before any CUDA use of the imports

import tio2  # noqa: E402
tio2.install(a.H, a.T_fs)
import common as cm  # noqa: E402
from engine import cu  # noqa: E402
import dist_yee as dy  # noqa: E402
import lens_eval as le  # noqa: E402
import train_closure as tc  # noqa: E402
import train_tio2 as tt  # noqa: E402
import yee3d_torch as yt  # noqa: E402

FILT = 16                                      # voxel rows of filter margin (8 sigma of the 40 nm filter)


class StripCoarse:
    """Classical tensors and the coarse solver of one strip (the train_tio2.Coarse parts without whole-grid work)."""

    def __init__(self, dev, nyl):
        fit = json.load(open(Path(__file__).with_name("k0n0_coarse_tio2.json")))["60"]
        self.grid = yt.Grid(tt.DX, tc.COURANT)
        self.cy = cu.CudaYee(yt.Simulation(self.grid, dev), fit["k0"], fit["n0"])
        self.eps_inf, coef, _ = tio2.fit_poles(tt.DX, tc.COURANT)
        self.cy.set_poles(coef, fit["m"])
        self.cy.ny = nyl + 2 * dy.GH
        self.P = self.grid.nz + 1

    def classical(self, rho):
        return tio2.coarse_classical_fast(rho, a.H, self.eps_inf, self.P)


def density(theta_rows, beta, mask_rows):
    """Design chain of design_lens_tio2 on rows extended by FILT voxel rows (cropped back)."""
    x = torch.sigmoid(cm._periodic_gauss(theta_rows, 2.0))[:, FILT:-FILT]
    rho = (math.tanh(beta * 0.5) + torch.tanh(beta * (x - 0.5))) / (2 * math.tanh(beta * 0.5))
    return rho * mask_rows


if __name__ == "__main__":
    if a.virtual:
        comm, ranks, dev = dy.LocalComm(), list(range(world)), "cuda"
        rank = 0
    else:
        import torch.distributed as dist
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
        torch.cuda.set_device(dev)
        comm, ranks = dy.NcclComm(), [rank]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z, levels, n20 = a.H // 20, a.H // 20 // a.zvox, L_nm // 20
    nyl = N // world                                                     # coarse rows per strip
    HV = 3 * dy.HC + FILT                                                # latent halo rows (voxels)
    strips = {s: StripCoarse(dev, nyl) for s in ranks}
    P = strips[ranks[0]].P
    act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
    net = None
    ar = json.load(open(Path(a.closure).with_name("args.json")))
    net = tt.ClosureTiO2(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
    net.load_state_dict(torch.load(a.closure, map_location=dev))
    for p_ in net.parameters():
        p_.requires_grad_(False)
    xg = (torch.arange(n20, device=dev) + 0.5) * 0.02 - L_nm * 1e-3 / 2
    rows = lambda s, h: torch.arange(3 * nyl * s - h, 3 * nyl * (s + 1) + h, device=dev) % n20
    mask_rows = lambda r: (torch.hypot(xg[None, :], xg[r][:, None]) <= a.diam_um / 2).float()   # disk on voxel rows r

    # all-silica normalization (laterally uniform: every strip has the same incident field)
    def silica_inputs(s):
        cy = strips[s].cy
        one = lambda p: torch.full((1, p, cy.ny, N), 1.0 / cm.EPS_SIO2, device=dev).sqrt()
        Wz = [torch.zeros((1, P, cy.ny, N), device=dev), torch.zeros((1, P, cy.ny, N), device=dev),
              torch.zeros((1, P - 1, cy.ny, N), device=dev)]
        return one(P), one(P), one(P - 1), torch.zeros((1, P, 12, cy.ny, N), device=dev), Wz
    with torch.no_grad():
        E0 = dy.run_strips(comm, [strips[s].cy for s in ranks], [silica_inputs(s) for s in ranks], active=act, trace=a.trace)
    e_ref = E0[0][0, :, 0].mean((-1, -2))
    li = list(range(len(cm.LAMBDAS_NM)))
    L_um = L_nm * 1e-3

    def fom_of(E):
        c = le.orders(E, 0.06, L_um) / e_ref[:, None, None, None]
        return le.fom_from_orders(c, torch.ones(len(li), device=dev), li, a.diam_um, a.focal_um, L_um)

    if a.virtual:                                         # the latent of the whole domain (as design_lens_tio2)
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        theta = torch.zeros(levels, n20, n20, device=dev).normal_(0, 0.1, generator=gen).requires_grad_(True)
    else:                                                 # the latent of this rank's rows only
        gen = torch.Generator(device=dev).manual_seed(a.seed * 100003 + rank)
        theta = torch.zeros(levels, 3 * nyl, n20, device=dev).normal_(0, 0.1, generator=gen).requires_grad_(True)
    params = [theta]
    opt = torch.optim.Adam(params, lr=a.lr)
    cys = [strips[s].cy for s in ranks]

    def strip_rho(s, beta):
        """Voxels (1, Z, 3 (nyl + 2 HC), n20) of strip s (its rows +- HC coarse rows)."""
        if a.virtual:
            th = theta.index_select(1, rows(s, HV))
        else:
            th = dy.halo_rows(theta, comm, HV)
        rho_d = density(th, beta, mask_rows(rows(s, 3 * dy.HC)))
        return rho_d.repeat_interleave(a.zvox, 0)[None]

    def model(beta):
        inputs = []
        for s in ranks:
            rho_ext = strip_rho(s, beta)
            Sx, Sy, Sz, OD, *W = dy.strip_inputs_chunked(strips[s], net, rho_ext, a.prep_chunk)
            inputs.append((Sx, Sy, Sz, OD, W))
        return dy.run_strips(comm, cys, inputs, active=act, trace=a.trace, segments=a.segments)

    def objective(Es):
        """Soft-min focal efficiency and the per-wavelength values; backward through all strips."""
        if a.virtual:
            foms = fom_of(torch.cat(Es, -2)[0])
            fom = -torch.logsumexp(-foms / 0.02, 0) * 0.02
            (-fom).backward()
            return float(fom), foms.detach()
        Ex = Es[0][0, :, 0]                                                           # (F, nyl, N) complex
        loc = torch.view_as_real(Ex).permute(0, 3, 1, 2).contiguous()                # (F, 2, nyl, N): re, im
        full = dy.gather_rows(loc.detach(), comm)
        stats = torch.zeros(1 + len(li), device=dev)
        g = None
        if rank == 0:
            Ef = full.requires_grad_(True)
            Ec = torch.complex(Ef[:, 0], Ef[:, 1])
            foms = fom_of(torch.stack([Ec, torch.zeros_like(Ec)], 1))                # Ey does not enter the objective
            fom = -torch.logsumexp(-foms / 0.02, 0) * 0.02
            g = torch.autograd.grad(-fom, Ef)[0]
            stats[0], stats[1:] = fom.detach(), foms.detach()
        comm.dist.broadcast(stats, 0)
        gl = dy.scatter_rows(g, loc, comm)
        torch.autograd.backward(Ex, torch.complex(gl[:, 0], gl[:, 1]))              # torch: grad = dL/dRe + i dL/dIm
        return float(stats[0]), stats[1:]

    hist, t0 = [], time.time()
    for it in range(a.steps):
        beta = 2.0 * (64 / 2.0) ** (it / max(a.steps - 1, 1))
        opt.zero_grad()
        fom, foms = objective(model(beta))
        if a.check and it == 0 and a.virtual:                    # the same gradient on the undivided domain
            gs = theta.grad.detach().clone()
            theta.grad = None
            one = StripCoarse(dev, N - 2 * dy.GH)                  # ny = N: the periodic domain without ghost rows
            x = torch.sigmoid(cm._periodic_gauss(theta, 2.0))
            rho = ((math.tanh(beta * 0.5) + torch.tanh(beta * (x - 0.5))) / (2 * math.tanh(beta * 0.5))
                   * mask_rows(torch.arange(n20, device=dev)))
            Sx, Sy, Sz, OD, *W = tt.solver_inputs(one, net, rho.repeat_interleave(a.zvox, 0)[None])
            E1 = cu.run_planes(one.cy, Sx, Sy, Sz, None, OD, W=W, reverse="auto", trace=a.trace, active=act)[0]
            foms1 = fom_of(E1)
            (torch.logsumexp(-foms1 / 0.02, 0) * 0.02).backward()
            rel = float((gs - theta.grad).abs().max() / theta.grad.abs().max())
            print(f"check: strips {world}  foms {[round(float(v), 6) for v in foms]}  single {[round(float(v), 6) for v in foms1]}"
                  f"  gradient rel. max diff {rel:.2e}", flush=True)
            theta.grad = gs
        opt.step()
        hist.append(dict(it=it, beta=beta, fom=fom, per_lambda=[round(float(v), 4) for v in foms], sec=time.time() - t0,
                         peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30))
        if rank == 0:
            print(hist[-1], flush=True)
            if (it + 1) % 25 == 0:
                json.dump(dict(args=vars(a), L_nm=L_nm, world=world, history=hist), open(out / "history.json", "w"), indent=1)
    torch.save(theta.detach().cpu(), out / f"theta_r{rank}.pt")
    if rank == 0:
        json.dump(dict(args=vars(a), L_nm=L_nm, world=world, history=hist, total_sec=time.time() - t0),
                  open(out / "history.json", "w"), indent=1)
