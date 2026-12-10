"""Long runs with the absorbing layers: largest field norm in windows of 5,000 steps after the source, held-out devices of the training
geometry (the runs of the paper use 1,190 steps), plain Yee, classical and learned 60 nm grids. usage: python test_absorber.py MODEL_DIR"""
import json
import math
import sys

import numpy as np
import torch

import solver as sv
import closure as cl
import structures as ss

net, fit = cl.load_net(sys.argv[1])
plain = dict(fit, k0=[0.0] * 6, n0=[0.0] * 6)                             # zero coefficients: the identity stencil
sv.install()
rows = []
for seed, kind in ((920000, "si"), (920001, "si"), (910000, "gap"), (900000, "train")):
    eps, waves, meta = ss.device(seed, kind)
    e = eps[None].cuda().float()
    for name in ("plain", "classical", "learned"):
        q = sv.Solver(60, stencils=plain if name == "plain" else fit)
        with torch.no_grad():
            T = sv.classical(e, q.g.nz + 1)
            T = net(e, T) if name == "learned" else T
        Sx, Sy, Sz, _, OD = sv.cu.plane_inputs(T)
        S, OD = [v.contiguous() for v in (Sx, Sy, Sz)], None if name == "plain" else OD.contiguous()
        st, buf, prof = q.new_state(1), q.buffers(1), q.profile(waves)[None]
        acc = torch.zeros((1, q.dft.shape[1], 2, 2, q.ny, q.nx), device="cuda")
        norm = lambda: math.sqrt(sum(float((st[k].double() ** 2).sum()) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")))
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
out = sv.CODE.parent / "runs_local" / "general"
out.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(out / "absorber.json", "w"), indent=1)
