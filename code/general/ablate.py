"""Classical 60 nm variants on the held-out samples: averaging and stencils. usage: python ablate.py DATA_DIR"""
import json, sys, time
from pathlib import Path
import torch
import solver as sv, train as tr
sv.install()
sets = {k: tr.load(sys.argv[1], k, True) for k in ("train", "gap", "si")}
sets = {k: v for k, v in sets.items() if v}
old = json.load(open(sv.CODE / "k0n0_coarse_sin.json"))["60"]
new = {dt: json.load(open(Path(__file__).with_name(f"k0n0_60_{dt}.json"))) for dt in ("0.42", "0.3")}
ref = {k: sum(float(r[m].mean()) for r, m in (sv.rel_error(b["o20"][None].cuda(), b["o"][None].cuda(), [b["meta"]["n_hi"]]) for b in v)) / len(v) for k, v in sets.items()}
print("20 nm reference grid against Richardson", ref)
for name, st, t in (("SiN stencils, octants", old, sv.octants), ("SiN stencils, edge-corrected", old, sv.classical),
                    ("new 0.42, octants", new["0.42"], sv.octants), ("new 0.42, edge-corrected", new["0.42"], sv.classical), ("new 0.30, edge-corrected", new["0.3"], sv.classical)):
    C = tr.Coarse(st); t0 = time.time()
    e = tr.evaluate(C, sets, tensors=t)
    print(f"{name:32s}", {k: round(v, 4) for k, v in e.items()}, f"{time.time() - t0:.1f} s", flush=True)
