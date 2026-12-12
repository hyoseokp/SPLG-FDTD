"""D4-symmetric layered metalens on the learned 60 nm grid, solved on one quarter of the cell (d4_yee).

Design: K layers of equal thickness (H / K) stacked directly; every layer an independent 2D freeform pattern, D4
symmetric (latent on one octant), with a minimum feature set by the Gaussian filter radius (--min-feature-nm) and a
tanh projection, extruded through the layer. The quarter's voxels (centre to cell edge) are extended by mirror halos
(exact for the symmetric structure), the classical tensors and closure run on that block and are cropped to the
quarter's coarse nodes; the quarter solver (mirror ghosts) gives the quarter exit field, unfolded to the full plane
for the isolated-aperture Rayleigh-Sommerfeld focus (lens_eval); soft minimum over the design wavelengths.
Schedule of the voxel-lens study: beta = 2 for 40 iterations, then +3 % per iteration up to --beta-max, Adam with
learning rate min(lr, 0.1 / beta); the binary design (threshold 0.5) is evaluated every --eval-every iterations and
the best binary iterate is saved.
--material selects the material/training modules (tio2 -> tio2, train_tio2; sin -> sin, train_sin).
usage: python design_lens_d4.py CLOSURE.pt OUT --material sin --layers 16 --H 3840 --diam-um 50 --focal-um 80
       python design_lens_d4.py CLOSURE.pt OUT --material tio2 --layers 2 --H 1200 --diam-um 6 --focal-um 9 --check"""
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
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--H", type=int, default=3840)
ap.add_argument("--min-feature-nm", type=float, default=102.0)
ap.add_argument("--diam-um", type=float, default=50)
ap.add_argument("--margin-um", type=float, default=2.0)
ap.add_argument("--focal-um", type=float, default=80)
ap.add_argument("--T-fs", type=float, default=None, help="default: 130 (sin), 60 (tio2)")
ap.add_argument("--steps", type=int, default=350)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--beta-max", type=float, default=4096.0)
ap.add_argument("--beta-rate", type=float, default=1.03, help="growth of beta per iteration after --beta-hold iterations")
ap.add_argument("--beta-hold", type=int, default=40)
ap.add_argument("--beta-fast-from", type=int, default=10 ** 9, help="from this iteration on beta grows by --beta-fast-rate")
ap.add_argument("--beta-fast-rate", type=float, default=1.03)
ap.add_argument("--src-gap-nm", type=int, default=480, help="source plane below the stack (sin layout)")
ap.add_argument("--mon-gap-nm", type=int, default=480, help="exit plane above the cladding (sin layout)")
ap.add_argument("--pml-nm", type=int, default=480, help="CPML thickness along z (sin layout)")
ap.add_argument("--closure-tile", type=int, default=0, help="node rows per strip of the closure network (0: whole quarter at once)")
ap.add_argument("--eval-every", type=int, default=10)
ap.add_argument("--lam", default=",".join(str(v) for v in range(420, 671, 5)), help="design wavelengths (nm); default 420-670 every 5 nm")
ap.add_argument("--trace", default="auto")
ap.add_argument("--segments", type=int, default=1)
ap.add_argument("--check", action="store_true", help="first gradient against the full-cell solver")
ap.add_argument("--no-closure", action="store_true", help="classical tensors only (no learned corrections)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fd-check", action="store_true", help="first gradient along a random direction against a central difference")
a = ap.parse_args()
if a.T_fs is None:
    a.T_fs = 130.0 if a.material == "sin" else 60.0
assert a.H % (60 * a.layers) == 0, "layer thickness must be a multiple of 60 nm (coarse node planes)"
L_nm = int(math.ceil((a.diam_um + 2 * a.margin_um) * 1000 / 120)) * 120          # N even: centre on a node plane
os.environ["LH_PERIOD_NM"] = str(L_nm)
os.environ["LH_LAMBDAS_NM"] = a.lam
env_h = "LH_TIO2_H" if a.material == "tio2" else "LH_SIN_H"
os.environ[env_h], os.environ[env_h.replace("_H", "_T_FS")] = str(a.H), str(a.T_fs)
os.environ["LH_SIN_SRC_GAP"], os.environ["LH_SIN_MON_GAP"], os.environ["LH_SIN_PML"] = str(a.src_gap_nm), str(a.mon_gap_nm), str(a.pml_nm)
os.environ["LH_CLOSURE_TILE"] = str(a.closure_tile)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

mat = importlib.import_module("tio2" if a.material == "tio2" else "sin")
mat.install(a.H, a.T_fs)
import common as cm  # noqa: E402
if a.material == "sin":
    from engine import cu
else:
    import cuda_yee as cu
import d4_yee as d4  # noqa: E402
import dist_yee as dy  # noqa: E402
import lens_eval as le  # noqa: E402

if a.mon_gap_nm != 480:
    le.PUPIL_GAP_UM = 0.48                                                # the pupil stays 480 nm above the cladding
tt = importlib.import_module("train_tio2" if a.material == "tio2" else "train_sin")


def octant_to_quarter(o):
    """(K, Lq, Lq) quarter (rows y >= 0, cols x >= 0 from the centre) of a D4-symmetric latent whose free part is
    the octant x >= y (entries above the diagonal are the mirror image)."""
    return torch.where(torch.ones_like(o[0], dtype=torch.bool).triu()[None], o, o.transpose(-1, -2))


def mirror_pad(x, h):
    """Mirror halo of h voxels on both sides of the last two axes (mirror planes on voxel boundaries)."""
    x = torch.cat([x[..., :, :h].flip(-1), x, x[..., :, -h:].flip(-1)], -1)
    return torch.cat([x[..., :h, :].flip(-2), x, x[..., -h:, :].flip(-2)], -2)


if __name__ == "__main__":
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    co = tt.Coarse(dev)
    N = co.grid.n
    Nq, P = N // 2, co.grid.nz + 1
    cyq = d4.quarter_cy(co.cy if not a.check else tt.Coarse(dev).cy, Nq)
    ar = json.load(open(Path(a.closure).with_name("args.json")))
    net = tt.ClosureTiO2(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
    net.load_state_dict(torch.load(a.closure, map_location=dev))
    for p_ in net.parameters():
        p_.requires_grad_(False)
    if a.no_closure:
        net = None
    n20, Z = L_nm // 20, a.H // 20
    Lq = n20 // 2                                                         # quarter voxels per axis
    zl = Z // a.layers                                                    # voxel layers per design layer
    HCV = 3 * dy.HC                                                       # voxel halo of the preprocessing
    sigma = a.min_feature_nm / 2 / 20                                     # Gaussian sigma (voxels): half the minimum feature
    FILT = int(math.ceil(4 * sigma)) + 2                                  # filter halo (4 sigma)
    xv = (torch.arange(Lq, device=dev) + 0.5) * 0.02                     # quarter voxel centres from the lens axis
    mask = (torch.hypot(xv[None, :], xv[:, None]) <= a.diam_um / 2).float()
    act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
    L_um = L_nm * 1e-3
    li = list(range(len(cm.LAMBDAS_NM)))
    with torch.no_grad():                                                 # all-SiO2 / substrate normalization
        e_ref = co.e_ref
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    theta = torch.zeros(a.layers, Lq, Lq, device=dev).normal_(0, 0.1, generator=gen).requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=a.lr)

    def quarter_voxels(beta):
        """(1, Z, Lq + 2 HCV, Lq + 2 HCV) voxels of the quarter with mirror halos."""
        t = mirror_pad(octant_to_quarter(theta), FILT + HCV)
        x = torch.sigmoid(cm._periodic_gauss(t, sigma))[..., FILT:-FILT, FILT:-FILT]
        rho = (math.tanh(beta * 0.5) + torch.tanh(beta * (x - 0.5))) / (2 * math.tanh(beta * 0.5))
        rho = rho * mirror_pad(mask[None], HCV)
        return rho.repeat_interleave(zl, 0)[None]

    def model(beta, binary=False):
        rho = quarter_voxels(beta)
        if binary:
            rho = (rho > 0.5).to(rho.dtype)
        Sx, Sy, Sz, OD, *W = tt.solver_inputs(co, net, rho)
        c = slice(HCV // 3, HCV // 3 + Nq + 1)
        crop = lambda t: t[..., c, c]
        Eq = d4.run_quarter(cyq, Nq, crop(Sx), crop(Sy), crop(Sz), crop(OD), [crop(w) for w in W], trace=a.trace,
                            active=act, segments=a.segments)[0]
        E = d4.unfold_exit(Eq[None])[0]
        cc = le.orders(E, 0.06, L_um) / e_ref[:, None, None, None]
        return le.fom_from_orders(cc, torch.ones(len(li), device=dev), li, a.diam_um, a.focal_um, L_um)

    if a.fd_check:                                                        # whole chain against a central difference
        softmin = lambda f: -torch.logsumexp(-f / 0.02, 0) * 0.02
        softmin(model(2.0)).backward()
        gr = theta.grad.detach().clone()
        rnd = torch.randn_like(theta, generator=torch.Generator(device=dev).manual_seed(1))
        rnd = torch.where(torch.ones_like(rnd[0], dtype=torch.bool).triu()[None], rnd, torch.zeros_like(rnd))
        ad = float((gr * rnd).sum())
        with torch.no_grad():
            th0 = theta.detach().clone()
            for h in (1e-2, 3e-3):
                theta.copy_(th0 + h * rnd)
                jp = float(softmin(model(2.0)))
                theta.copy_(th0 - h * rnd)
                jm = float(softmin(model(2.0)))
                print(f"h {h:g}: central difference {(jp - jm) / (2 * h):.6e}  adjoint {ad:.6e}  rel {abs((jp - jm) / (2 * h) - ad) / abs(ad):.2e}", flush=True)
        raise SystemExit

    hist, t0, beta = [], time.time(), 2.0
    best = dict(fom=-math.inf)
    for it in range(a.steps):
        if it >= a.beta_hold:
            beta = min(beta * (a.beta_rate if it < a.beta_fast_from else a.beta_fast_rate), a.beta_max)
        for g in opt.param_groups:
            g["lr"] = min(a.lr, 0.1 / beta)
        ev, fbm = it % a.eval_every == 0 or it == a.steps - 1, None
        if ev:                                                            # binary iterate
            with torch.no_grad():
                fb = model(beta, binary=True)
                fbm = float(-torch.logsumexp(-fb / 0.02, 0) * 0.02)
                if fbm > best["fom"]:
                    best = dict(fom=fbm, it=it, beta=beta, per_lambda=[round(float(v), 4) for v in fb],
                                theta=theta.detach().cpu(),
                                quarter_binary=(quarter_voxels(beta)[..., HCV:-HCV, HCV:-HCV] > 0.5).cpu().to(torch.uint8))
        opt.zero_grad()
        foms = model(beta)
        fom = -torch.logsumexp(-foms / 0.02, 0) * 0.02
        (-fom).backward()
        if a.check and it == 0:                                           # the same objective on the full cell
            gq = theta.grad.detach().clone()
            theta.grad = None
            rq = quarter_voxels(beta)[..., HCV:-HCV, HCV:-HCV]            # (1, Z, Lq, Lq) quarter voxels
            full = torch.cat([rq.flip(-1), rq], -1)
            full = torch.cat([full.flip(-2), full], -2)                    # centre at the cell middle
            T, Wc = co.classical(full)
            if net is not None:
                T, Wc = tt.apply_closure(net, full, T, Wc, co.eps_inf)
            E1 = cu.run(co.cy, T, W=list(Wc), reverse="auto", trace=a.trace, active=act)[0]
            cc = le.orders(E1, 0.06, L_um) / e_ref[:, None, None, None]
            f1 = le.fom_from_orders(cc, torch.ones(len(li), device=dev), li, a.diam_um, a.focal_um, L_um)
            (torch.logsumexp(-f1 / 0.02, 0) * 0.02).backward()
            rel = float((gq - theta.grad).abs().max() / theta.grad.abs().max())
            print(f"check: quarter foms {[round(float(v), 5) for v in foms.detach()]}\n       full    foms "
                  f"{[round(float(v), 5) for v in f1.detach()]}\n       gradient rel. max diff {rel:.2e}", flush=True)
            theta.grad = gq
        opt.step()
        hist.append(dict(it=it, beta=beta, fom=float(fom.detach()), per_lambda=[round(float(v), 4) for v in foms.detach()],
                         binary_fom=fbm,
                         sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30))
        print(hist[-1], flush=True)
        if (it + 1) % 25 == 0:
            json.dump(dict(args=vars(a), L_nm=L_nm, history=hist), open(out / "history.json", "w"), indent=1)
    torch.save(dict(theta=best["theta"], quarter_binary=best["quarter_binary"], it=best["it"], beta=best["beta"]), out / "design.pt")
    best_info = {k: best[k] for k in ("fom", "it", "beta", "per_lambda")}
    json.dump(dict(args=vars(a), L_nm=L_nm, history=hist, best_binary=best_info, total_sec=time.time() - t0),
              open(out / "history.json", "w"), indent=1)
