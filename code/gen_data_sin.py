"""Reference data for SiN / SiO2 multilayer stacks on 20 nm voxels (sin.random_sin): the CUDA Yee solver with the
dispersion-optimized stencils of each grid and the pole coupling M (k0n0_fine_sin.json; --plain: plain stencils at
Courant 0.99 / sqrt 3) and the explicit Lorentz poles of SiN fitted per grid, at 20 and 10 nm, exact edge averaging of
the aligned voxels; x-polarized normal incidence from the silica substrate, exit orders in the air above the SiO2
cladding at the wavelengths of LH_LAMBDAS_NM, normalized by an all-silica run.

usage: LH_LAMBDAS_NM=... python gen_data_sin.py OUT_DIR SEED_START COUNT [SHARD] [--H 3840 --clad 600 --T-fs 130]
       [--plain] [--seed-stride N]
Use START=0 COUNT=48 --seed-stride 10 in a fresh directory to generate only the held-out stacks.
Shards: rho (float16, (S, H/20, 120, 120) voxels), meta, seed, o20, o10 (complex64, (S, F, 2, 2K+1, 2K+1)), sec."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import sin

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("start", type=int)
ap.add_argument("count", type=int)
ap.add_argument("shard", type=int, nargs="?", default=10)
ap.add_argument("--seed-stride", type=int, default=1, help="spacing between seeds, e.g. 10 for held-out stacks")
ap.add_argument("--H", type=int, default=3840)
ap.add_argument("--clad", type=int, default=600)
ap.add_argument("--T-fs", type=float, default=130.0)
ap.add_argument("--plain", action="store_true", help="plain Yee reference grids (no dispersion-optimized stencils)")
a = ap.parse_args()
if min(a.shard, a.seed_stride) < 1 or a.count < 0:
    ap.error("Shard size and seed stride must be positive and count non-negative")
sin.install(a.H, a.T_fs, a.clad)
import common as cm  # noqa: E402
from engine import cu, paper_data  # noqa: E402
import metrics as mt  # noqa: E402
from gen_data import KEEP  # noqa: E402

GRIDS = (20, 10)


def solver(dx):
    fit = None if a.plain else json.load(open(Path(__file__).with_name("k0n0_fine_sin.json")))[str(dx)]
    dt = 0.99 / np.sqrt(3) if a.plain else fit["dt"]
    control = {"dt": dt, "k0": (0.,)*6, "n0": (0.,)*6}
    sim = paper_data(dx, control if a.plain else fit, "cuda")
    g = sim.g
    cy = cu.CudaYee(sim, None if a.plain else fit["k0"], None if a.plain else fit["n0"])
    eps_inf, coef, err = sin.fit_poles(dx, dt)
    cy.set_poles(coef, None if a.plain else fit["m"])                  # M goes with the corrected stencils
    return dict(g=g, cy=cy, eps_inf=eps_inf, pole_err=err)


def exit_orders(s, rho):
    dx = s["g"].spec["dx_nm"]
    eps, W = sin.reference_edges(rho, dx, s["eps_inf"])
    k0, k1 = s["g"].spec["k_slab"]                                     # poles live in the stack only
    with torch.no_grad():
        E = cu.run_edges(s["cy"], *[(1 / e)[None] for e in eps], W=[w[None] for w in W], active=(k0 - 3, k1 + 3))
    return E


if __name__ == "__main__":
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    schedule = dict(sin.reference_schedule(a.T_fs, KEEP), grids=list(GRIDS), plain=a.plain)
    sin.check_reference(out, schedule)
    requested = range(a.start, a.start + a.count * a.seed_stride, a.seed_stride)
    pending = []
    for offset in range(0, a.count, a.shard):
        seeds = list(requested[offset:offset + a.shard])
        path = out / f"shard_{seeds[0]:06d}.npz"
        if path.exists():
            with np.load(path) as saved:
                if saved["seed"].tolist() != seeds:
                    raise ValueError(f"Different seed list in {path}. Use a fresh output directory.")
        else:
            pending.append((path, seeds))
    if not pending:
        raise SystemExit(0)

    S = {dx: solver(dx) for dx in GRIDS}
    e_ref = {}
    for dx in GRIDS:                                                  # all-silica normalization
        z = torch.zeros(a.H // 20, cm.PERIOD_NM // 20, cm.PERIOD_NM // 20, device="cuda")
        eps, W = sin.reference_edges(z, dx, S[dx]["eps_inf"])
        with torch.no_grad():
            E = cu.run_edges(S[dx]["cy"], *[torch.full_like(e, 1 / cm.EPS_SIO2)[None] for e in eps], W=[w[None] for w in W])
        e_ref[dx] = E[0, :, 0].mean((-1, -2))
        del z, eps, W, E  # independent normalization buffers can exceed 800 MiB at 10 nm
    schedule.update(steps={dx: S[dx]["g"].steps for dx in GRIDS},
                    poles={dx: dict(eps_inf=S[dx]["eps_inf"], max_dn=S[dx]["pole_err"]) for dx in GRIDS})
    tmp = out / ".meta.tmp.json"
    tmp.write_text(json.dumps(schedule, allow_nan=False, indent=1) + "\n", encoding="utf8")
    tmp.replace(out / "meta.json")
    for path, seeds in pending:
        rec = dict(rho=[], meta=[], seed=seeds, **{f"o{dx}": [] for dx in GRIDS}, sec=[])
        for sd in seeds:
            t0 = time.time()
            rho, meta = sin.random_sin(sd)
            for dx in GRIDS:
                E = exit_orders(S[dx], rho.cuda())
                if not torch.isfinite(E).all():
                    raise RuntimeError(f"non-finite fields, seed {sd}, dx {dx}")
                o = mt.orders_native(E, dx)[0] / e_ref[dx][:, None, None, None]
                rec[f"o{dx}"].append(mt.crop_orders(o, 2 * KEEP + 1).cpu().numpy().astype(np.complex64))
            rec["rho"].append(rho.numpy().astype(np.float16))
            rec["meta"].append(json.dumps(meta))
            rec["sec"].append(time.time() - t0)
        tmp = path.with_name("." + path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in rec.items()})
        tmp.replace(path)
        print(f"{path.name}: {len(seeds)} samples, {np.mean(rec['sec']):.1f} s/sample, "
              f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
