"""Reciprocity of the mode converter efficiency. TE0 -> TE1 through the device and TE1 -> TE0 through the mirrored device should have the same
efficiency. Prints T = sqrt(forward * backward) and the mismatch b = sqrt(forward / backward).
usage: python test_reciprocity.py MODEL_DIR DESIGNS_DIR OUT.json GRID [GRID ...]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import solver as sv
import cases as cs
import design as de
import waveguide as wg
from closure import load_net

model, folder, dst = sys.argv[1:4]
P = de.Converter()
t = P.target
pi, po = P.ports
res = json.load(open(dst)) if Path(dst).exists() else {}


def backward(s, eps, net):
    src = po.source(s, t)
    if not hasattr(s, "_mode_back"):
        g = cs.place(P.out[None], "si")[0][None].expand(P.Z, -1, -1).to(s.dev)
        s._mode_back = po.amplitudes(s, wg.solve(s, g, src, net))[0, :, t]
    return (pi.amplitudes(s, wg.solve(s, eps, src, net))[0, :, 0] / s._mode_back).abs() ** 2


for dx in map(int, sys.argv[4:]):
    for kind in ("classical", "learned"):
        net, st = load_net("classical" if kind == "classical" else model)
        if dx == 60 or kind == "classical":                                                       # one solver for all designs on the fine grids
            s = sv.Solver(dx, sponge_nm=P.sponge, stencils=st if dx == 60 else None)
        for d in sorted(Path(folder).glob(f"converter_{kind}_*")):
            key = f"{d.name}_{dx}"
            if key in res:
                continue
            rho = torch.tensor(np.load(d / "design.npz")["rho"]).cuda()
            n = net if dx == 60 else None
            with torch.no_grad():
                f = P.figures(s, P.volume(rho), n)[:, t]
                P.inp, P.out = P.out, P.inp                                                       # mirrored device: wide guide first
                eps = P.volume(rho.flip(0))
                P.inp, P.out = P.out, P.inp
                b = backward(s, eps, n)
            res[key] = dict(forward=f.tolist(), backward=b.tolist())
            T, e = torch.sqrt(f * b), torch.sqrt(f / b)
            print(f"{key}: forward mean {f.mean():.4f} min {f.min():.4f} | backward mean {b.mean():.4f} min {b.min():.4f} | T mean {T.mean():.4f} min {T.min():.4f}"
                  f" max {T.max():.4f} | b {e.min():.4f} - {e.max():.4f}", flush=True)
            json.dump(res, open(dst, "w"))
