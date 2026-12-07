"""Passivity and stability check of a lens layout on the 60 nm model: transmitted power fraction of the
propagating exit orders (must be <= 1), focal figure of merit with the correct domain period, and the
stability certificate dt^2 lambda_max / 4 of the assembled operator.
usage: python check_lens.py DESIGN_DIR CLOSURE.pt [--no-closure] [--grey]"""
import json
import math
import os
import sys
from pathlib import Path

D = Path(sys.argv[1])
H = json.load(open(D / "history.json"))
os.environ["LH_PERIOD_NM"] = str(H["L_nm"])               # before importing common

import numpy as np   # noqa: E402
import torch         # noqa: E402

import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import hodge_build as hb  # noqa: E402
import lens_eval as le  # noqa: E402
import metrics as mt  # noqa: E402
import train_closure as tc  # noqa: E402
import yee3d_torch as yt  # noqa: E402


def power_fraction(c, L_um):
    """c (F, 2, n, n) tangential exit orders normalized by the incident field in silica -> (F,) transmitted
    power / incident power."""
    n = c.shape[-1]
    k = le.kvec(n, L_um, c.device)
    kx, ky = k[None, :], k[:, None]
    out = []
    for l, lam in enumerate(cm.LAMBDAS_NM):
        k0 = 2 * math.pi / (lam * 1e-3)
        kt2 = kx ** 2 + ky ** 2
        prop = kt2 < k0 ** 2
        kz = torch.sqrt((k0 ** 2 - kt2).clamp_min(1e-12))
        et2 = c[l, 0].abs() ** 2 + c[l, 1].abs() ** 2
        ez2 = (kx * c[l, 0] + ky * c[l, 1]).abs() ** 2 / kz ** 2
        out.append(float(((kz / (cm.N_SIO2 * k0)) * (et2 + ez2))[prop].sum()))
    return np.array(out)


if __name__ == "__main__":
    dev = "cuda"
    a = H["args"]
    L_um = H["L_nm"] * 1e-3
    n_c = H["L_nm"] // tc.DX
    rho = np.load(D / ("rho.npy" if "--grey" in sys.argv else "rho_binary.npy")).astype(np.float32)
    rho = torch.tensor(rho, device=dev).reshape(1, *rho.shape[-2:])
    g = yt.Grid(tc.DX, tc.COURANT, n_lat=n_c)
    sim = yt.Simulation(g, dev)
    cy = cu.CudaYee(sim, tc.FIT["k0"], tc.FIT["n0"])
    lam_idx = [cm.LAMBDAS_NM.index(int(v)) for v in a["lam"].split(",")]
    with torch.no_grad():
        Tsub = yt.Hodge(torch.zeros(1, 4, 4, n_c, n_c, device=dev), eps_layer_uniform=cm.EPS_SIO2,
                        eps_air=cm.EPS_SIO2).plane_tensors(g)
        e_inc = cu.run(cy, Tsub)[0, :, 0].mean((-1, -2))
        Ts = hb.full_subpixel(rho, 6)
        if "--no-closure" not in sys.argv:
            net = tc.load_closure(sys.argv[2], dev).eval()
            Ts = tc.corrected_tensors(Ts, net(rho, Ts))
        Tp = yt.Hodge(Ts).plane_tensors(g)
        E = cu.run(cy, Tp)[0]
        c = mt.orders_native(E[None], tc.DX)[0] / e_inc[:, None, None, None]
        P = power_fraction(c, L_um)
        fom = le.lens_fom_native(E, tc.DX, e_inc, lam_idx, a["diam_um"], a["focal_um"], L_um).cpu().numpy()
        cert = tc.COURANT ** 2 * sim.lambda_max(Tp, yt.k_diagonals(Tp), None, torch.tensor(tc.FIT["k0"], device=dev),
                                                torch.tensor(tc.FIT["n0"], device=dev)) / 4
        # bare interface: power fraction of a flat silica / air interface (no layer)
        Tb = yt.Hodge(torch.zeros(1, 4, 4, n_c, n_c, device=dev), eps_layer_uniform=1.0).plane_tensors(g)
        Eb = cu.run(cy, Tb)[0]
        Pb = power_fraction(mt.orders_native(Eb[None], tc.DX)[0] / e_inc[:, None, None, None], L_um)
    out = dict(design=str(D), power_fraction=P.round(4).tolist(), bare_interface=Pb.round(4).tolist(),
               fom=fom.round(4).tolist(), certificate=cert, history_binary_pred=H.get("binary_pred"))
    print(json.dumps(out))
    json.dump(out, open(D / ("check_grey.json" if "--grey" in sys.argv else "check.json"), "w"), indent=1)
