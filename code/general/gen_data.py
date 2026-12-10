"""Reference data of training and tests: random devices (structures.device) on the 20 and 10 nm grids, exit orders normalized by a
homogeneous silica run. usage: python gen_data.py OUT KIND SEED_START COUNT [SHARD]   (resumes at the first missing shard)
Shards: seed, meta (json), dev (device voxels, (S, H / 20, n, n)), o20, o10 (S, F, 2, 2 KEEP + 1, 2 KEEP + 1). The voxels are stored because
thresholded voxels at the rounding limit depend on the machine.
usage: python gen_data.py --add-voxels OUT    adds dev to shards of this machine written without it"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import solver as sv
import structures as ss

if __name__ == "__main__" and sys.argv[1] == "--add-voxels":
    sv.install()
    for f in sorted(Path(sys.argv[2]).glob("*.npz")):
        z = dict(np.load(f))
        if "dev" not in z:
            z["dev"] = np.stack([ss.layers(ss.device(int(s), f.name.split("_")[0])[0]).numpy() for s in z["seed"]])
            np.savez_compressed(f.with_suffix(".tmp.npz"), **z)
            f.with_suffix(".tmp.npz").replace(f)
            print(f.name, "voxels added")
elif __name__ == "__main__":
    out, kind, start, count = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    shard = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    out.mkdir(parents=True, exist_ok=True)
    sv.install()
    S = None
    for s0 in range(start, start + count, shard):
        path = out / f"{kind}_{s0:06d}.npz"
        if path.exists():
            continue
        S = S or {dx: sv.Solver(dx) for dx in (20, 10)}
        rec, t0 = dict(seed=[], meta=[], dev=[], o20=[], o10=[]), time.time()
        for seed in range(s0, min(s0 + shard, start + count)):
            eps, waves, meta = ss.device(seed, kind)
            for dx in (20, 10):
                o = S[dx].orders(S[dx].run_reference(eps, S[dx].profile(waves)[None]))[0]
                assert torch.isfinite(o).all(), (seed, dx)
                rec[f"o{dx}"].append(o.cpu().numpy().astype(np.complex64))
            rec["seed"].append(seed)
            rec["dev"].append(ss.layers(eps).numpy())
            rec["meta"].append(json.dumps(meta))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in rec.items()})
        tmp.replace(path)
        print(f"{path.name}: {(time.time() - t0) / len(rec['seed']):.1f} s/sample", flush=True)
