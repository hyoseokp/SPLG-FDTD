"""Reference data for dispersive TiO2 volumes on 20 nm voxels: the CUDA Yee solver with the explicit two-pole ADE
(fitted per grid) at 20 and 10 nm, exact edge averaging of the aligned voxels, and optionally the dispersion-
optimized stencils of each grid (k0n0_fine_tio2.json); x-polarized normal incidence from the silica substrate,
exit orders at the wavelengths of LH_LAMBDAS_NM.

usage: LH_LAMBDAS_NM=... python gen_data_tio2.py OUT_DIR SEED_START COUNT [SHARD] [--H 1200] [--plain]
Shards: rho (float16, (S, H/20, 120, 120) voxels), meta, o20, o10 (complex64, (S, F, 2, 2K+1, 2K+1)), sec."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import tio2

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("start", type=int)
ap.add_argument("count", type=int)
ap.add_argument("shard", type=int, nargs="?", default=10)
ap.add_argument("--H", type=int, default=1200)
ap.add_argument("--T-fs", type=float, default=60.0)
ap.add_argument("--plain", action="store_true", help="plain Yee reference grids (no dispersion-optimized stencils)")
a = ap.parse_args()
tio2.install(a.H, a.T_fs)
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import metrics as mt  # noqa: E402
import yee3d_torch as yt  # noqa: E402
from gen_data import KEEP  # noqa: E402

GRIDS = (20, 10)


def solver(dx):
    fit = None if a.plain else json.load(open(Path(__file__).with_name("k0n0_fine_tio2.json")))[str(dx)]
    dt = 0.99 / np.sqrt(3) if a.plain else fit["dt"]
    g = yt.Grid(dx, dt)
    sim = yt.Simulation(g, "cuda")
    cy = cu.CudaYee(sim, None if a.plain else fit["k0"], None if a.plain else fit["n0"])
    eps_inf, coef, _ = tio2.fit_poles(dx, dt)
    cy.set_poles(coef, None if a.plain else fit.get("m"))                 # M goes with the corrected stencils
    return dict(g=g, cy=cy, eps_inf=eps_inf)


def exit_orders(s, dx, rho):
    eps, W = tio2.reference_edges(rho, dx, a.H, s["eps_inf"])
    k0, k1 = s["g"].spec["k_slab"]                                     # poles live in the slab only
    with torch.no_grad():
        E = cu.run_edges(s["cy"], *[(1 / e)[None] for e in eps], W=[w[None] for w in W], active=(k0 - 3, k1 + 3))
    return E


if __name__ == "__main__":
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = {dx: solver(dx) for dx in GRIDS}
    e_ref = {}
    for dx in GRIDS:                                                  # all-silica normalization
        z = torch.zeros(a.H // 20, cm.PERIOD_NM // 20, cm.PERIOD_NM // 20, device="cuda")
        eps, W = tio2.reference_edges(z, dx, a.H, S[dx]["eps_inf"])
        with torch.no_grad():
            E = cu.run_edges(S[dx]["cy"], *[torch.full_like(e, 1 / cm.EPS_SIO2)[None] for e in eps], W=[w[None] for w in W])
        e_ref[dx] = E[0, :, 0].mean((-1, -2))
    json.dump(dict(grids=GRIDS, keep=KEEP, period_nm=cm.PERIOD_NM, lambdas_nm=list(cm.LAMBDAS_NM), H_nm=a.H, T_fs=a.T_fs,
                   plain=a.plain, steps={dx: S[dx]["g"].steps for dx in GRIDS}), open(out / "meta.json", "w"), indent=1)
    for s0 in range(a.start, a.start + a.count, a.shard):
        path = out / f"shard_{s0:06d}.npz"
        if path.exists():
            continue
        seeds = list(range(s0, min(s0 + a.shard, a.start + a.count)))
        rec = dict(rho=[], meta=[], seed=seeds, **{f"o{dx}": [] for dx in GRIDS}, sec=[])
        for sd in seeds:
            t0 = time.time()
            rho, meta = tio2.random_tio2(sd, a.H)
            for dx in GRIDS:
                E = exit_orders(S[dx], dx, rho.cuda())
                if not torch.isfinite(E).all():
                    raise RuntimeError(f"non-finite fields, seed {sd}, dx {dx}")
                o = mt.orders_native(E, dx)[0] / e_ref[dx][:, None, None, None]
                rec[f"o{dx}"].append(mt.crop_orders(o, 2 * KEEP + 1).cpu().numpy().astype(np.complex64))
            rec["rho"].append(rho.numpy().astype(np.float16))
            rec["meta"].append(json.dumps(meta))
            rec["sec"].append(time.time() - t0)
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in rec.items()})
        print(f"{path.name}: {len(seeds)} samples, {np.mean(rec['sec']):.1f} s/sample", flush=True)
