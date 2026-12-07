"""Baseline of design_lens_d4.py: the same D4-symmetric layered lens, parametrization, objective and schedule, optimized
directly on a reference grid (dispersion-optimized stencils and poles of k0n0_fine_sin.json, exact edge averaging of the
20 nm voxels, no closure), with the same exact adjoint on one quarter of the cell. The checkpoint (theta, Adam state,
history) is rewritten every --save-every iterations, and a run restarted with the same OUT continues from it.
--fd-check compares the first gradient along a random direction with a central difference and stops.
usage: python design_lens_d4_fine.py OUT --layers 16 --H 1920 --diam-um 10 --focal-um 5.10 [--dx 20] [--segments 4]"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--layers", type=int, default=16)
ap.add_argument("--H", type=int, default=3840)
ap.add_argument("--min-feature-nm", type=float, default=102.0)
ap.add_argument("--diam-um", type=float, default=10)
ap.add_argument("--margin-um", type=float, default=2.0)
ap.add_argument("--focal-um", type=float, default=5.10)
ap.add_argument("--T-fs", type=float, default=130.0)
ap.add_argument("--steps", type=int, default=350)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--beta-max", type=float, default=4096.0)
ap.add_argument("--eval-every", type=int, default=10)
ap.add_argument("--save-every", type=int, default=5)
ap.add_argument("--lam", default=",".join(str(v) for v in range(420, 671, 5)))
ap.add_argument("--trace", default="auto")
ap.add_argument("--segments", type=int, default=1)
ap.add_argument("--dx", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fd-check", action="store_true")
ap.add_argument("--init", default=None, help="design.pt of an earlier design: start from its latent field and beta (fine-grid finish)")
a = ap.parse_args()
assert a.H % (60 * a.layers) == 0
L_nm = int(math.ceil((a.diam_um + 2 * a.margin_um) * 1000 / 120)) * 120          # the cell of design_lens_d4
os.environ["LH_PERIOD_NM"] = str(L_nm)
os.environ["LH_LAMBDAS_NM"] = a.lam
os.environ["LH_SIN_H"], os.environ["LH_SIN_T_FS"] = str(a.H), str(a.T_fs)

import numpy as np   # noqa: E402
import torch         # noqa: E402

import sin as mat    # noqa: E402
mat.install(a.H, a.T_fs)
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import d4_yee as d4  # noqa: E402
import lens_eval as le  # noqa: E402
import yee3d_torch as yt  # noqa: E402

HV = 4                                                                    # voxel halo of the edge averages


def octant_to_quarter(o):
    return torch.where(torch.ones_like(o[0], dtype=torch.bool).triu()[None], o, o.transpose(-1, -2))


def mirror_pad(x, h):
    x = torch.cat([x[..., :, :h].flip(-1), x, x[..., :, -h:].flip(-1)], -1)
    return torch.cat([x[..., :h, :].flip(-2), x, x[..., -h:, :].flip(-2)], -2)


if __name__ == "__main__":
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fit = json.load(open(Path(__file__).with_name("k0n0_fine_sin.json")))[str(a.dx)]
    g = yt.Grid(a.dx, fit["dt"])
    Nq = g.n // 2
    cy = d4.quarter_cy(cu.CudaYee(yt.Simulation(g, dev), fit["k0"], fit["n0"]), Nq)
    ei, coef, _ = mat.fit_poles(a.dx, g.courant)
    cy.set_poles(coef, fit["m"])
    k0, k1 = g.spec["k_slab"]
    act = (k0 - 3, k1 + 3)
    per = 20 // a.dx
    crop = slice(HV * per, HV * per + Nq + 1)
    n20, Z = L_nm // 20, a.H // 20
    Lq, zl = n20 // 2, Z // a.layers
    sigma = a.min_feature_nm / 2 / 20
    FILT = int(math.ceil(4 * sigma)) + 2
    xv = (torch.arange(Lq, device=dev) + 0.5) * 0.02
    mask = (torch.hypot(xv[None, :], xv[:, None]) <= a.diam_um / 2).float()
    L_um = L_nm * 1e-3
    li = list(range(len(cm.LAMBDAS_NM)))

    def solve(vox):
        """Exit-plane Ex, Ey of the full cell from (Z, Lq, Lq) quarter voxels; differentiable."""
        eps, W = mat.reference_edges(mirror_pad(vox, HV), a.dx, ei)
        S = [(1 / e)[None].sqrt()[..., crop, crop].contiguous() for e in eps]
        Wq = [w[None][..., crop, crop].contiguous() for w in W]
        return d4.unfold_exit(d4.run_quarter(cy, Nq, *S, None, Wq, trace=a.trace, active=act, segments=a.segments))[0]

    with torch.no_grad():                                                 # all-silica normalization
        z = torch.zeros(Z, Lq, Lq, device=dev)
        eps, W = mat.reference_edges(mirror_pad(z, HV), a.dx, ei)
        S = [torch.full_like(e, 1 / cm.EPS_SIO2).sqrt()[None][..., crop, crop].contiguous() for e in eps]
        Wq = [w[None][..., crop, crop].contiguous() for w in W]
        e_inc = d4.unfold_exit(d4.run_quarter(cy, Nq, *S, None, Wq, trace=a.trace, active=act))[0][:, 0].mean((-1, -2))
    print(f"grid {a.dx} nm: quarter {Nq + 1} x {Nq + 1} x {g.nz + 1} nodes, {g.steps} steps", flush=True)

    gen = torch.Generator(device=dev).manual_seed(a.seed)
    theta = torch.zeros(a.layers, Lq, Lq, device=dev).normal_(0, 0.1, generator=gen).requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=a.lr)

    def voxels(beta):
        t = mirror_pad(octant_to_quarter(theta), FILT)
        x = torch.sigmoid(cm._periodic_gauss(t, sigma))[..., FILT:-FILT, FILT:-FILT]
        rho = (math.tanh(beta * 0.5) + torch.tanh(beta * (x - 0.5))) / (2 * math.tanh(beta * 0.5))
        return (rho * mask[None]).repeat_interleave(zl, 0)

    def model(beta, binary=False):
        rho = voxels(beta)
        if binary:
            rho = (rho > 0.5).to(rho.dtype)
        cc = le.orders(solve(rho), a.dx * 1e-3, L_um) / e_inc[:, None, None, None]
        return le.fom_from_orders(cc, torch.ones(len(li), device=dev), li, a.diam_um, a.focal_um, L_um)

    softmin = lambda f: -torch.logsumexp(-f / 0.02, 0) * 0.02
    if a.fd_check:
        t0 = time.time()
        J = softmin(model(2.0))
        J.backward()
        print(f"one gradient: {time.time() - t0:.1f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        gr = theta.grad.detach().clone()
        rnd = torch.randn_like(theta, generator=torch.Generator(device=dev).manual_seed(1))
        rnd = torch.where(torch.ones_like(rnd[0], dtype=torch.bool).triu()[None], rnd, torch.zeros_like(rnd))
        ad = float((gr * rnd).sum())
        with torch.no_grad():
            th0 = theta.detach().clone()
            res = {}
            for h in (1e-2, 3e-3):
                theta.copy_(th0 + h * rnd)
                jp = float(softmin(model(2.0)))
                theta.copy_(th0 - h * rnd)
                jm = float(softmin(model(2.0)))
                res[h] = (jp - jm) / (2 * h)
                print(f"h {h:g}: central difference {res[h]:.6e}  adjoint {ad:.6e}  rel {abs(res[h] - ad) / abs(ad):.2e}", flush=True)
        raise SystemExit

    hist, t_prev, beta, it0 = [], 0.0, 2.0, 0
    best = dict(fom=-math.inf)
    ck = out / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False)
        theta.data.copy_(s["theta"])
        opt.load_state_dict(s["opt"])
        hist, beta, it0, best, t_prev = s["hist"], s["beta"], s["it"], s["best"], s["sec"]
        print(f"resumed at iteration {it0}", flush=True)
    elif a.init:                                                          # latent of a coarse-grid design, at its beta
        s = torch.load(a.init, map_location=dev, weights_only=False)
        n = min(s["theta"].shape[-1], Lq)                                 # another margin: only the lens disk matters
        theta.data.zero_()
        theta.data[:, :n, :n] = s["theta"][:, :n, :n]
        beta = float(s["beta"])
    t0 = time.time()
    for it in range(it0, a.steps):
        if it >= 40 or a.init:
            beta = min(beta * 1.03, a.beta_max)
        for g_ in opt.param_groups:
            g_["lr"] = min(a.lr, 0.1 / beta)
        ev, fbm = it % a.eval_every == 0 or it == a.steps - 1, None
        if ev:
            with torch.no_grad():
                fb = model(beta, binary=True)
                fbm = float(softmin(fb))
                if fbm > best["fom"]:
                    best = dict(fom=fbm, it=it, beta=beta, per_lambda=[round(float(v), 4) for v in fb],
                                theta=theta.detach().cpu(), quarter_binary=(voxels(beta)[None] > 0.5).cpu().to(torch.uint8))
        opt.zero_grad()
        foms = model(beta)
        fom = softmin(foms)
        (-fom).backward()
        opt.step()
        hist.append(dict(it=it, beta=beta, fom=float(fom.detach()), per_lambda=[round(float(v), 4) for v in foms.detach()],
                         binary_fom=fbm, sec=t_prev + time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30))
        print(hist[-1], flush=True)
        if (it + 1) % a.save_every == 0:
            torch.save(dict(theta=theta.detach(), opt=opt.state_dict(), hist=hist, beta=beta, it=it + 1, best=best,
                            sec=t_prev + time.time() - t0), ck)
            json.dump(dict(args=dict(vars(a), material="sin"), L_nm=L_nm, history=hist), open(out / "history.json", "w"), indent=1)
    torch.save(dict(theta=best["theta"], quarter_binary=best["quarter_binary"], it=best["it"], beta=best["beta"]), out / "design.pt")
    json.dump(dict(args=dict(vars(a), material="sin"), L_nm=L_nm, history=hist,
                   best_binary={k: best[k] for k in ("fom", "it", "beta", "per_lambda")}, total_sec=hist[-1]["sec"]),
              open(out / "history.json", "w"), indent=1)
    print("DONE", flush=True)
