"""Validation 3 and first baseline: random freeform layers.
(a) yee3d_torch at 20 nm (diagonal subpixel) against TorchFDTD at 20 nm: exit orders should agree to ~1e-5.
(b) classical 60 nm schemes (staircase, diagonal subpixel, full-tensor subpixel) against TorchFDTD 20 nm."""
import json
import sys
import time

import numpy as np
import torch

import common as cm
import hodge_build as hb
import metrics as mt
import tfd_ref
import yee3d_torch as yt

dev = "cuda"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2


def mine(dx, courant, T_layer, ref=False):
    g = yt.Grid(dx, courant)
    sim = yt.Simulation(g, dev)
    with torch.no_grad():
        if ref:
            E = sim.run(yt.Hodge(T_layer[:1], eps_layer_uniform=cm.EPS_SIO2, eps_air=cm.EPS_SIO2))
            return E[0, :, 0].mean((-1, -2))
        return sim.run(yt.Hodge(T_layer))


if __name__ == "__main__":
    gen = torch.Generator().manual_seed(1)
    pats = cm.random_patterns(B, gen)
    rho = pats["rho"]
    lam = np.array(cm.LAMBDAS_NM)
    mask = mt.propagating_mask(60, lam)
    out = {}

    t0 = time.time()
    tref = tfd_ref.build(20)
    sub = tfd_ref.run(tref, tfd_ref.eps_array(tref["spec"], 180, eps_layer=cm.EPS_SIO2, eps_air=cm.EPS_SIO2))[0][:, :, 0].mean(1)
    c_tfd = []
    for b in range(B):
        maps = [m[0].numpy() for m in cm.diagonal_layer_eps(rho[b:b + 1], 2)]
        f, _ = tfd_ref.run(tref, tfd_ref.eps_array(tref["spec"], 180, maps=maps))
        c_tfd.append(mt.orders_tfd(f, 180, 20) / torch.as_tensor(sub)[:, None, None, None])
    c_tfd = torch.stack(c_tfd)                                            # (B, F, 2, 180, 180)
    print(f"TorchFDTD 20 nm: {time.time() - t0:.0f} s for {B + 1} runs", flush=True)

    t0 = time.time()
    T20 = hb.diagonal_subpixel(rho, 2).to(dev)
    e_ref = mine(20, 0.99 / np.sqrt(3), T20, ref=True)
    c_m20 = mt.orders_native(mine(20, 0.99 / np.sqrt(3), T20), 20) / e_ref[None, :, None, None, None]
    print(f"mine 20 nm: {time.time() - t0:.0f} s", flush=True)
    m180 = mt.propagating_mask(180, lam)
    e = mt.rel_error(c_m20.cpu(), c_tfd, m180)
    out["mine20_vs_tfd20"] = e.numpy().tolist()
    print("(a) mine 20 nm vs TorchFDTD 20 nm, rel err per lambda:", np.round(e.numpy().max(0), 6), flush=True)

    c_ref60 = mt.crop_orders(c_tfd, 60)
    for name, fn in (("staircase", hb.staircase), ("diag_subpixel", hb.diagonal_subpixel), ("full_subpixel", hb.full_subpixel)):
        T60 = fn(rho, 6).to(dev)
        e_ref60 = mine(60, 0.42, T60, ref=True)
        c60 = mt.orders_native(mine(60, 0.42, T60), 60) / e_ref60[None, :, None, None, None]
        e = mt.rel_error(c60.cpu(), c_ref60, mask)
        out[name] = e.numpy().tolist()
        print(f"(b) 60 nm {name:>14} vs TorchFDTD 20 nm: mean over samples per lambda {np.round(e.numpy().mean(0), 3)}", flush=True)
    json.dump(dict(lambdas=lam.tolist(), patterns=dict(ell_px=pats["ell_px"].tolist(), eta=pats["eta"].tolist(),
                                                        beta=[float(v) for v in pats["beta"]]), **out),
              open("../runs_local_baseline.json", "w"), indent=1)
