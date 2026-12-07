"""Single-domain (no tiles) freeform metalens design on the learned 60 nm grid.

Design chain: latent (10 nm raster) -> Gaussian filter (20 nm) -> tanh projection -> density -> learned
closure tensors -> CUDA solver with exact adjoint -> exit-plane spectra -> Rayleigh-Sommerfeld propagation of
the field inside the aperture (an isolated lens: no light of the periodic images reaches the focus) -> focal
intensity relative to an ideal lens of the same aperture. The whole aperture is one periodic domain with an
air margin; there is no tiling and no locally periodic assumption.

usage: python design_lens.py CLOSURE.pt OUT_DIR --diam-um 50 --focal-um 80 --steps 120 [--lam 450,540,635]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import common as cm
import cuda_yee as cu
import hodge_build as hb
import lens_eval as le
import train_closure as tc
import yee3d_torch as yt


def project(theta, beta, eta=0.5):
    x = torch.sigmoid(cm._periodic_gauss(theta, 2.0))
    return (math.tanh(beta * eta) + torch.tanh(beta * (x - eta))) / (math.tanh(beta * eta) + math.tanh(beta * (1 - eta)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("closure")
    ap.add_argument("out")
    ap.add_argument("--diam-um", type=float, default=50)
    ap.add_argument("--margin-um", type=float, default=3.0)
    ap.add_argument("--focal-um", type=float, default=80)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lam", default="450,540,635")
    ap.add_argument("--no-closure", action="store_true", help="classical subpixel + K0/N0 only (baseline design)")
    a = ap.parse_args()
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L_nm = int(math.ceil((a.diam_um + 2 * a.margin_um) * 1000 / 120)) * 120          # multiple of 60 and 20 nm
    n_c, n_p = L_nm // tc.DX, L_nm // cm.PIX_NM
    lam_nm = [int(v) for v in a.lam.split(",")]
    li = [cm.LAMBDAS_NM.index(l) for l in lam_nm]
    g = yt.Grid(tc.DX, tc.COURANT, n_lat=n_c)
    sim = yt.Simulation(g, dev)
    cy = cu.CudaYee(sim, tc.FIT["k0"], tc.FIT["n0"])
    net = tc.load_closure(a.closure, dev).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    with torch.no_grad():                                                            # incident normalization
        Tsub = yt.Hodge(torch.zeros(1, 4, 4, n_c, n_c, device=dev), eps_layer_uniform=cm.EPS_SIO2,
                        eps_air=cm.EPS_SIO2).plane_tensors(g)
        e_inc = cu.run(cy, Tsub)[0, :, 0].mean((-1, -2))                            # (F,)
    xp = (torch.arange(n_p, device=dev) + 0.5) * cm.PIX_NM * 1e-3 - L_nm * 1e-3 / 2
    design = (torch.hypot(xp[None, :], xp[:, None]) <= a.diam_um / 2)
    L_um = L_nm * 1e-3
    theta = torch.zeros(1, n_p, n_p, device=dev).normal_(0, 0.1).requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=a.lr)
    hist = []
    t0 = time.time()
    for it in range(a.steps):
        beta = 2.0 * (64 / 2.0) ** (it / max(a.steps - 1, 1))
        rho = project(theta, beta) * design
        Ts = hb.full_subpixel(rho, 6)
        T = Ts if a.no_closure else tc.corrected_tensors(Ts, net(rho, Ts))
        E = cu.run(cy, yt.Hodge(T).plane_tensors(g))[0]
        foms = le.lens_fom_native(E, tc.DX, e_inc, li, a.diam_um, a.focal_um, L_um)
        fom = -torch.logsumexp(-foms / 0.02, 0) * 0.02                               # soft minimum over wavelengths
        opt.zero_grad()
        (-fom).backward()
        opt.step()
        hist.append(dict(it=it, beta=beta, fom=float(fom.detach()), per_lambda=[float(v) for v in foms.detach()], sec=time.time() - t0))
        print(hist[-1], flush=True)
        if (it + 1) % 20 == 0 or it == a.steps - 1:
            np.save(out / "rho.npy", rho.detach().cpu().numpy()[0].astype(np.float16))
            json.dump(dict(args=vars(a), L_nm=L_nm, history=hist), open(out / "history.json", "w"), indent=1)
            np.save(out / "theta.npy", theta.detach().cpu().numpy()[0])
    # final binary layout and its prediction on the coarse model
    with torch.no_grad():
        rho_b = (project(theta, 64.0) > 0.5).float() * design
        Ts = hb.full_subpixel(rho_b, 6)
        T = Ts if a.no_closure else tc.corrected_tensors(Ts, net(rho_b, Ts))
        E = cu.run(cy, yt.Hodge(T).plane_tensors(g))[0]
        fb = le.lens_fom_native(E, tc.DX, e_inc, li, a.diam_um, a.focal_um, L_um)
    np.save(out / "rho_binary.npy", rho_b.cpu().numpy()[0].astype(np.uint8))
    json.dump(dict(args=vars(a), L_nm=L_nm, history=hist, binary_pred=[float(v) for v in fb],
                   total_sec=time.time() - t0), open(out / "history.json", "w"), indent=1)
    print("binary layout predicted per-wavelength FoM:", [round(float(v), 4) for v in fb], flush=True)
