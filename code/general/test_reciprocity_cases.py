"""Reciprocity of the waveguide test cases, as in test_reciprocity.py: every output mode is launched through the mirrored device and read
in the input mode. Mismatch of the amplitudes b = sqrt(|forward| / |backward|).
usage: python test_reciprocity_cases.py MODEL_DIR CASES_DIR OUT.json GRID [GRID ...] -- NAME [NAME ...]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import solver as sv
import cases as cs
import waveguide as wg
from closure import load_net

model, folder, dst = sys.argv[1:4]
i = sys.argv.index("--")
res = json.load(open(dst)) if Path(dst).exists() else {}
for dx in map(int, sys.argv[4:i]):
    for name in sys.argv[i + 1:]:
        for kind in ("classical", "learned") if dx == 60 else ("reference",):
            key = f"{name}_{kind}_{dx}"
            if key in res:
                continue
            net, st = load_net(model if kind == "learned" else "classical")
            net = net if dx == 60 else None
            cs.guide_install()
            case = eps, _, out, cnt = cs.guide_case(name)
            pi, po = ports = wg.Port(case[1], 1), wg.Port(out, cnt)
            s = sv.Solver(dx, sponge_nm=480, stencils=st if dx == 60 else None)
            with torch.no_grad():
                f = np.abs(cs.guide_amplitudes(s, name, case, ports, net) if dx == 60 else np.load(Path(folder) / f"guide_{name}.npz")[f"a{dx}"])
                b = []
                for m in range(po.count):
                    src = po.source(s, m)
                    launched = po.amplitudes(s, wg.solve(s, out[None].expand(eps.shape[0], -1, -1), src, net))[0, :, m]
                    b.append((pi.amplitudes(s, wg.solve(s, eps.flip(0), src, net))[0, :, 0] / launched).abs().cpu().numpy())
            b = np.stack(b, 1)
            res[key] = dict(forward=f.tolist(), backward=b.tolist())
            json.dump(res, open(dst, "w"))
            e = np.sqrt(f / b)
            print(key, "| amplitude", np.round(np.sqrt(f * b).mean(0), 4), "| b min", np.round(e.min(0), 4), "max", np.round(e.max(0), 4), flush=True)
            del s
            torch.cuda.empty_cache()
