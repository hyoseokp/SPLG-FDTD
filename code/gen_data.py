"""Reference data: TorchFDTD at 20 nm and 10 nm for random freeform patches (x-polarized normal incidence).

usage: python gen_data.py OUT_DIR SEED_START COUNT [SHARD]
Each shard file holds rho (float16, 10 nm raster), pattern metadata and the normalized exit-plane orders
|m|, |n| <= KEEP of both grids (complex64, (S, F, 2, 2K+1, 2K+1)); the continuum reference is the
Richardson combination (4 o10 - o20) / 3, formed at training time."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common as cm
import metrics as mt
import tfd_ref

KEEP = 12
GRIDS = (20, 10)


def substrate_reference(ref):
    sp = ref["spec"]
    f, _ = tfd_ref.run(ref, tfd_ref.eps_array(sp, ref["n"], eps_layer=cm.EPS_SIO2, eps_air=cm.EPS_SIO2))
    return f[:, :, 0].mean(1)


if __name__ == "__main__":
    out, start, count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    shard = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    out.mkdir(parents=True, exist_ok=True)
    refs = {dx: tfd_ref.build(dx) for dx in GRIDS}
    e_ref = {dx: substrate_reference(refs[dx]) for dx in GRIDS}
    json.dump(dict(grids=GRIDS, keep=KEEP, period_nm=cm.PERIOD_NM, lambdas_nm=cm.LAMBDAS_NM,
                   steps={dx: refs[dx]["steps"] for dx in GRIDS}), open(out / "meta.json", "w"), indent=1)
    for s0 in range(start, start + count, shard):
        path = out / f"shard_{s0:06d}.npz"
        if path.exists():
            continue
        seeds = list(range(s0, min(s0 + shard, start + count)))
        rec = dict(rho=[], ell=[], eta=[], beta=[], seed=seeds, **{f"o{dx}": [] for dx in GRIDS}, sec=[])
        for sd in seeds:
            t0 = time.time()
            pat = cm.random_patterns(1, torch.Generator().manual_seed(sd))
            rho = pat["rho"]
            for dx in GRIDS:
                f, _ = tfd_ref.run(refs[dx], tfd_ref.eps_array(refs[dx]["spec"], refs[dx]["n"], maps=tfd_ref.layer_maps(rho, dx)))
                if not np.isfinite(f).all():
                    raise RuntimeError(f"non-finite fields, seed {sd}, dx {dx}")
                o = mt.orders_tfd(f, refs[dx]["nq"], dx) / torch.as_tensor(e_ref[dx])[:, None, None, None]
                rec[f"o{dx}"].append(mt.crop_orders(o, 2 * KEEP + 1).numpy().astype(np.complex64))
            rec["rho"].append(rho[0].numpy().astype(np.float16))
            rec["ell"].append(float(pat["ell_px"][0]))
            rec["eta"].append(float(pat["eta"][0]))
            rec["beta"].append(float(pat["beta"][0]))
            rec["sec"].append(time.time() - t0)
        np.savez(path, **{k: np.asarray(v) for k, v in rec.items()})
        print(f"{path.name}: {len(seeds)} samples, {np.mean(rec['sec']):.1f} s/sample", flush=True)
