"""Single-domain volumetric TiO2 metalens on the learned 60 nm grid: 20 nm design voxels of dispersive TiO2 (the
parametrization of the volumetric lens), classical octant tensors and pole weights, learned closure, explicit poles
with the coupling M, exact adjoint by reverse reconstruction, isolated-aperture Rayleigh-Sommerfeld focus.

Design chain: latent on design voxels (20 nm laterally, `--zvox` voxels per design level vertically) -> lateral
Gaussian filter (40 nm) -> sigmoid -> tanh projection -> density, masked to a disk -> classical tensors + closure ->
solver -> exit orders -> focal efficiency at each design wavelength relative to the ideal lens; soft minimum.

usage: python design_lens_tio2.py CLOSURE.pt OUT_DIR --diam-um 20 --focal-um 30 --H 1200 [--no-closure]"""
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
ap.add_argument("--zvox", type=int, default=3, help="20 nm voxel layers per design level (3: 60 nm levels)")
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--lam", default="420,450,470,510,540,570,600,635,670")
ap.add_argument("--no-closure", action="store_true")
a = ap.parse_args()
L_nm = int(math.ceil((a.diam_um + 2 * a.margin_um) * 1000 / 120)) * 120
os.environ["LH_PERIOD_NM"] = str(L_nm)
os.environ["LH_LAMBDAS_NM"] = a.lam
os.environ["LH_TIO2_H"], os.environ["LH_TIO2_T_FS"] = str(a.H), str(a.T_fs)

import numpy as np   # noqa: E402
import torch         # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

import tio2          # noqa: E402
tio2.install(a.H, a.T_fs)
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import lens_eval as le  # noqa: E402
import train_tio2 as tt  # noqa: E402


def density(theta, beta, mask):
    x = torch.sigmoid(cm._periodic_gauss(theta, 2.0))                               # 40 nm filter on 20 nm voxels
    rho = (math.tanh(beta * 0.5) + torch.tanh(beta * (x - 0.5))) / (2 * math.tanh(beta * 0.5))
    return rho * mask


if __name__ == "__main__":
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = a.H // 20
    levels = Z // a.zvox
    n20 = L_nm // 20
    co = tt.Coarse(dev)
    act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
    net = None
    if not a.no_closure:
        ar = json.load(open(Path(a.closure).with_name("args.json")))
        net = tt.ClosureTiO2(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
        net.load_state_dict(torch.load(a.closure, map_location=dev))
        for p in net.parameters():
            p.requires_grad_(False)
    xp_ = (torch.arange(n20, device=dev) + 0.5) * 0.02 - L_nm * 1e-3 / 2
    mask = (torch.hypot(xp_[None, :], xp_[:, None]) <= a.diam_um / 2).float()
    L_um = L_nm * 1e-3
    li = list(range(len(cm.LAMBDAS_NM)))
    theta = torch.zeros(levels, n20, n20, device=dev).normal_(0, 0.1).requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=a.lr)

    def model(rho_d):
        rho = rho_d.repeat_interleave(a.zvox, 0)[None]                              # (1, Z, n20, n20)
        # tensors and closure recomputed in the backward pass: only the voxels are kept while the solver runs
        Sx, Sy, Sz, OD, *W = checkpoint(tt.solver_inputs, co, net, rho, use_reentrant=False)
        E = cu.run_planes(co.cy, Sx, Sy, Sz, None, OD, W=W, reverse="auto", trace="auto", active=act)[0]
        c = le.orders(E, 0.06, L_um) / co.e_ref[:, None, None, None]
        return le.fom_from_orders(c, torch.ones(len(li), device=dev), li, a.diam_um, a.focal_um, L_um)

    hist, t0 = [], time.time()
    for it in range(a.steps):
        beta = 2.0 * (64 / 2.0) ** (it / max(a.steps - 1, 1))
        foms = model(density(theta, beta, mask))
        fom = -torch.logsumexp(-foms / 0.02, 0) * 0.02
        opt.zero_grad()
        (-fom).backward()
        opt.step()
        hist.append(dict(it=it, beta=beta, fom=float(fom.detach()), per_lambda=[round(float(v), 4) for v in foms.detach()],
                         sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30))
        print(hist[-1], flush=True)
        if (it + 1) % 25 == 0:
            json.dump(dict(args=vars(a), L_nm=L_nm, history=hist), open(out / "history.json", "w"), indent=1)
    with torch.no_grad():
        rho_b = (density(theta, 64.0, mask) > 0.5).float() * mask
        fb = model(rho_b)
    np.save(out / "rho_binary.npy", rho_b.repeat_interleave(a.zvox, 0).cpu().numpy().astype(np.uint8))
    json.dump(dict(args=vars(a), L_nm=L_nm, history=hist, binary_pred=[float(v) for v in fb], total_sec=time.time() - t0),
              open(out / "history.json", "w"), indent=1)
    print("binary layout predicted per-wavelength FoM:", [round(float(v), 4) for v in fb], flush=True)
