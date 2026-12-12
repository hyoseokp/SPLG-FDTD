"""Long runs with the absorbing layers: largest field norm in windows of 5,000 steps after the source, held-out devices of the training
geometry (the runs of the paper use 1,190 steps), plain Yee, classical and learned 60 nm grids. Run with models/L0 and select the two engines with SPLG_ENGINE."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import solver as sv
import closure as cl
import structures as ss

CASES = {920000: "si", 920001: "si", 910000: "gap", 900000: "train"}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
parser.add_argument("--seeds", type=int, nargs="+", choices=CASES, default=list(CASES))
parser.add_argument(
    "--models", nargs="+", default=("plain", "classical", "learned"),
    choices=("plain", "classical", "learned", "identity_octants", "corrected_diagonal"),
    help="The extra controls separate the nonlocal filters from off-diagonal octant couplings.",
)
parser.add_argument("--output", type=Path, default=sv.CODE.parent / "runs_local" / "general" / "absorber.json")
args = parser.parse_args()
dtype = getattr(torch, args.dtype)
net, fit = cl.load_net(args.model)
if net is None:
    parser.error("Pass a network directory such as models/L0")
net.to(dtype=dtype)
plain = dict(fit, k0=[0.0] * 6, n0=[0.0] * 6)                             # zero coefficients: the identity stencil
sv.install()
rows = []
for seed in args.seeds:
    kind = CASES[seed]
    eps, waves, _ = ss.device(seed, kind)
    e = eps[None].to("cuda", dtype)
    for name in args.models:
        stencils = plain if name in ("plain", "identity_octants") else fit
        diagonal = name in ("plain", "corrected_diagonal")
        q = sv.Solver(60, dtype=dtype, stencils=stencils)
        with torch.no_grad():
            T = sv.classical(e, q.g.nz + 1)
            T = net(e, T) if name == "learned" else T
        Sx, Sy, Sz, _, OD = sv.cu.plane_inputs(T)
        S, OD = [v.contiguous() for v in (Sx, Sy, Sz)], None if diagonal else OD.contiguous()
        st, buf, prof = q.new_state(1), q.buffers(1), q.profile(waves)[None]
        acc = torch.zeros((1, q.dft.shape[1], 2, 2, q.ny, q.nx), device="cuda", dtype=dtype)

        def norm():
            fields = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
            value = math.sqrt(sum(float((st[k].double() ** 2).sum()) for k in fields))
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite field at seed {seed} with {name} in {args.dtype}")
            return value

        peak = 0.0
        for m in range(q.g.steps):
            q.gstep(st, m, S, OD, prof, acc, buf)
            peak = max(peak, norm()) if m % 20 == 0 else peak
        end, out = norm(), []
        q.wave = np.zeros(1)
        for _ in range(12):
            top = 0.0
            for m in range(5000):
                q.gstep(st, 0, S, OD, prof, acc, buf)
                top = max(top, norm()) if m % 100 == 0 else top
            out.append(top / peak)
        rows.append(dict(seed=seed, kind=kind, model=name, steps=q.g.steps, end=end / peak, windows=out))
        print(kind, seed, name, f"norm / peak: end of run {end / peak:.2e}, then", " ".join(f"{v:.1e}" for v in out), flush=True)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n", encoding="utf8", newline="\n")
