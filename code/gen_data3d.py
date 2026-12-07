"""Reference data for volumetric structures: TorchFDTD at 20 and 10 nm for random 3D densities in the 720 nm slab
(x-polarized normal incidence), at the wavelengths of LH_LAMBDAS_NM (a dense set for spectral training).

usage: LH_LAMBDAS_NM=... python gen_data3d.py OUT_DIR SEED_START COUNT [SHARD]
Each shard holds rho (float16, (S, 72, 240, 240) on 10 nm voxels), the family description and the normalized
exit-plane orders |m|, |n| <= KEEP of both grids (complex64, (S, F, 2, 2K+1, 2K+1))."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common as cm
import metrics as mt
import tfd_fast
import tfd_ref
import vol3d
from gen_data import GRIDS, KEEP, substrate_reference

if __name__ == "__main__":
    tfd_fast.enable()
    out, start, count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    shard = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    out.mkdir(parents=True, exist_ok=True)
    refs = {dx: tfd_ref.build(dx) for dx in GRIDS}
    e_ref = {dx: substrate_reference(refs[dx]) for dx in GRIDS}
    json.dump(dict(grids=GRIDS, keep=KEEP, period_nm=cm.PERIOD_NM, lambdas_nm=list(cm.LAMBDAS_NM), slab_nm=cm.LAYER_NM,
                   vox_nm=vol3d.VOX_NM, steps={dx: refs[dx]["steps"] for dx in GRIDS}), open(out / "meta.json", "w"), indent=1)
    for s0 in range(start, start + count, shard):
        path = out / f"shard_{s0:06d}.npz"
        if path.exists():
            continue
        seeds = list(range(s0, min(s0 + shard, start + count)))
        rec = dict(rho=[], meta=[], seed=seeds, **{f"o{dx}": [] for dx in GRIDS}, sec=[])
        for sd in seeds:
            t0 = time.time()
            rho, meta = vol3d.random_volume(sd)
            for dx in GRIDS:
                maps = vol3d.reference_maps(rho.cuda(), dx, refs[dx]["spec"]["z_nodes"])
                f, _ = tfd_ref.run(refs[dx], tfd_ref.eps_array3d(refs[dx]["spec"], refs[dx]["n"], maps))
                if not np.isfinite(f).all():
                    raise RuntimeError(f"non-finite fields, seed {sd}, dx {dx}")
                o = mt.orders_tfd(f, refs[dx]["nq"], dx) / torch.as_tensor(e_ref[dx])[:, None, None, None]
                rec[f"o{dx}"].append(mt.crop_orders(o, 2 * KEEP + 1).numpy().astype(np.complex64))
            rec["rho"].append(rho.numpy().astype(np.float16))
            rec["meta"].append(json.dumps(meta))
            rec["sec"].append(time.time() - t0)
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in rec.items()})
        print(f"{path.name}: {len(seeds)} samples, {np.mean(rec['sec']):.1f} s/sample", flush=True)
