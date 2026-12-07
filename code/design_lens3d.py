"""Single-domain volumetric metalens on the learned 60 nm grid (octant closure, exact adjoint, reverse reconstruction).

Design chain: latent on design voxels (20 nm laterally, 60 nm vertically, 12 levels in the 720 nm slab; or one level
with --extruded) -> lateral Gaussian filter (20 nm) -> sigmoid -> tanh projection -> density, masked to a disk ->
10 nm raster -> classical octant tensors + learned closure -> CUDA solver -> exit orders -> Rayleigh-Sommerfeld
focus of the isolated aperture, relative to the ideal lens. Objective: soft minimum over the design wavelengths.

usage: python design_lens3d.py CLOSURE.pt OUT_DIR --diam-um 20 --focal-um 30 [--extruded] [--no-closure]"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("closure")
ap.add_argument("out")
ap.add_argument("--diam-um", type=float, default=20)
ap.add_argument("--margin-um", type=float, default=2.0)
ap.add_argument("--focal-um", type=float, default=30)
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--lam", default="450,540,635")
ap.add_argument("--levels", type=int, default=12)
ap.add_argument("--extruded", action="store_true", help="one design level for the whole slab height")
ap.add_argument("--no-closure", action="store_true", help="classical octant tensors + K0/N0 only")
a = ap.parse_args()
L_nm = int(math.ceil((a.diam_um + 2 * a.margin_um) * 1000 / 120)) * 120          # multiple of 60 and 20 nm
os.environ["LH_PERIOD_NM"] = str(L_nm)
os.environ["LH_LAMBDAS_NM"] = a.lam

import numpy as np   # noqa: E402
import torch         # noqa: E402

import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import lens_eval as le  # noqa: E402
import train3d as t3  # noqa: E402
import vol3d         # noqa: E402
import yee3d_torch as yt  # noqa: E402


def density(theta, beta, mask):
    x = torch.sigmoid(cm._periodic_gauss(theta, 1.0))                               # 20 nm filter on 20 nm voxels
    eta = 0.5
    rho = (math.tanh(beta * eta) + torch.tanh(beta * (x - eta))) / (math.tanh(beta * eta) + math.tanh(beta * (1 - eta)))
    return rho * mask


def raster(rho_d, levels):
    """Design voxels (levels, n20, n20) -> 10 nm raster (1, 72, n10, n10)."""
    r = rho_d.repeat_interleave(2, -1).repeat_interleave(2, -2)
    return r.repeat_interleave(vol3d.NZV // levels, 0)[None]


if __name__ == "__main__":
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    levels = 1 if a.extruded else a.levels
    assert vol3d.NZV % levels == 0
    n_c, n20 = L_nm // t3.DX, L_nm // 20
    g = yt.Grid(t3.DX, t3.tc.COURANT, n_lat=n_c)
    sim = yt.Simulation(g, dev)
    cy = cu.CudaYee(sim, t3.tc.FIT["k0"], t3.tc.FIT["n0"])
    P = g.nz + 1
    net = None
    if not a.no_closure:
        ar = json.load(open(Path(a.closure).with_name("args.json")))
        net = t3.ClosureNet3D(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
        net.load_state_dict(torch.load(a.closure, map_location=dev))
        for p in net.parameters():
            p.requires_grad_(False)
    with torch.no_grad():
        Tsub = yt.Hodge(torch.zeros(1, 4, 4, n_c, n_c, device=dev), eps_layer_uniform=cm.EPS_SIO2,
                        eps_air=cm.EPS_SIO2).plane_tensors(g)
        e_inc = cu.run(cy, Tsub)[0, :, 0].mean((-1, -2))
    xp_ = (torch.arange(n20, device=dev) + 0.5) * 0.02 - L_nm * 1e-3 / 2
    mask = (torch.hypot(xp_[None, :], xp_[:, None]) <= a.diam_um / 2).float()
    L_um = L_nm * 1e-3
    li = list(range(len(cm.LAMBDAS_NM)))
    theta = torch.zeros(levels, n20, n20, device=dev).normal_(0, 0.1).requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=a.lr)

    def model(rho_d):
        r10 = raster(rho_d, levels)
        Tc = vol3d.full_octant_tensors(vol3d.slab_octant_tensors(r10), P, t3.SLAB0)
        T = Tc if net is None else t3.apply_closure(net, r10, Tc)
        E = cu.run(cy, T, reverse="auto", trace="cpu")[0]
        return le.lens_fom_native(E, t3.DX, e_inc, li, a.diam_um, a.focal_um, L_um)

    hist, t0 = [], time.time()
    for it in range(a.steps):
        beta = 2.0 * (64 / 2.0) ** (it / max(a.steps - 1, 1))
        foms = model(density(theta, beta, mask))
        fom = -torch.logsumexp(-foms / 0.02, 0) * 0.02
        opt.zero_grad()
        (-fom).backward()
        opt.step()
        hist.append(dict(it=it, beta=beta, fom=float(fom.detach()), per_lambda=[float(v) for v in foms.detach()],
                         sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30))
        print(hist[-1], flush=True)
        if (it + 1) % 25 == 0:
            json.dump(dict(args=vars(a), L_nm=L_nm, levels=levels, history=hist), open(out / "history.json", "w"), indent=1)
    with torch.no_grad():
        rho_b = (density(theta, 64.0, mask) > 0.5).float() * mask
        fb = model(rho_b)
    np.save(out / "rho_binary.npy", rho_b.cpu().numpy().astype(np.uint8))
    json.dump(dict(args=vars(a), L_nm=L_nm, levels=levels, history=hist, binary_pred=[float(v) for v in fb],
                   total_sec=time.time() - t0), open(out / "history.json", "w"), indent=1)
    print("binary layout predicted per-wavelength FoM:", [round(float(v), 4) for v in fb], flush=True)
