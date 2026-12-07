"""Canonical out-of-distribution test patterns with TorchFDTD 20 nm and 10 nm references.

usage: python gen_testsets.py OUT_DIR
Families: uniform films, 1D gratings, tilted gratings, narrow gap pairs, discs and rings, post arrays."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common as cm
import gen_data as gd
import metrics as mt
import tfd_ref

N = cm.PERIOD_NM // cm.PIX_NM
xc = (np.arange(N) + 0.5) * cm.PIX_NM          # pixel centres, nm


def canonical():
    X, Y = np.meshgrid(xc, xc)                 # [y, x]
    P = cm.PERIOD_NM
    pats = {}
    pats["film_full"] = np.ones((N, N))
    pats["film_grey50"] = np.full((N, N), 0.5)
    for per, ff in ((400, 0.3), (400, 0.6), (600, 0.5), (800, 0.25)):
        pats[f"grating_p{per}_f{ff}"] = ((X % per) < ff * per).astype(float)
    for (p, q) in ((1, 1), (1, 2), (2, 3)):    # stripes normal to (p, q) with period P / hypot(p, q) over the cell
        phase = (p * X + q * Y) / P
        pats[f"tilted_{p}{q}"] = ((phase % 1.0) < 0.4).astype(float)
    for gap in (20, 30, 40, 60, 80):
        w = 300
        c = P / 2
        a = (np.abs(X - (c - gap / 2 - w / 2)) < w / 2) | (np.abs(X - (c + gap / 2 + w / 2)) < w / 2)
        pats[f"gap{gap}"] = (a & (np.abs(Y - c) < 600)).astype(float)
    R = np.hypot(X - P / 2, Y - P / 2)
    for r in (300, 500, 700):
        pats[f"disc_r{r}"] = (R < r).astype(float)
    for r, w in ((600, 120), (800, 200)):
        pats[f"ring_r{r}_w{w}"] = (np.abs(R - r) < w / 2).astype(float)
    for w in (80, 140, 200):
        a = 300
        pats[f"posts_a{a}_w{w}"] = (((X % a) < w) & ((Y % a) < w)).astype(float)
    return {k: torch.tensor(v, dtype=torch.float32)[None] for k, v in pats.items()}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    refs = {dx: tfd_ref.build(dx) for dx in gd.GRIDS}
    e_ref = {dx: gd.substrate_reference(refs[dx]) for dx in gd.GRIDS}
    pats = canonical()
    rec = dict(name=[], rho=[], **{f"o{dx}": [] for dx in gd.GRIDS})
    for name, rho in pats.items():
        t0 = time.time()
        for dx in gd.GRIDS:
            f, _ = tfd_ref.run(refs[dx], tfd_ref.eps_array(refs[dx]["spec"], refs[dx]["n"], maps=tfd_ref.layer_maps(rho, dx)))
            o = mt.orders_tfd(f, refs[dx]["nq"], dx) / torch.as_tensor(e_ref[dx])[:, None, None, None]
            rec[f"o{dx}"].append(mt.crop_orders(o, 2 * gd.KEEP + 1).numpy().astype(np.complex64))
        rec["name"].append(name)
        rec["rho"].append(rho[0].numpy().astype(np.float16))
        print(f"{name}: {time.time() - t0:.1f} s", flush=True)
    np.savez(out / "canonical.npz", **{k: np.asarray(v) for k, v in rec.items()})
