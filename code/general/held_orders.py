"""Transmitted diffraction orders of the 60 held-out structures for several trained networks, with the reference and a vertical cut of every
structure: data of the field maps and of the per-structure errors.
usage: python held_orders.py DATA_DIR OUT.npz NAME=FOLDER ...     (folder of train.py, or of peds.py if its path contains "peds")"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import solver as sv  # first: sets the module path
import closure as cl
import common as cm
import peds as pe
import train as tr

data, dst, models = sys.argv[1], sys.argv[2], [a.split("=") for a in sys.argv[3:]]
sv.install()
st = json.load(open(Path(__file__).with_name("k0n0_60_0.42.json")))
s = sv.Solver(60, stencils=st)
P = s.g.nz + 1
NET = {}
for name, d in models:
    c = torch.load(Path(d) / "last.pt", map_location="cuda")
    NET[name] = pe.PEDS().cuda() if "peds" in str(d) else cl.Closure().cuda()
    NET[name].load_state_dict(c["net"])
    assert "stencils" not in c or c["stencils"]["k0"] == st["k0"]
out, meta = {}, []
with torch.no_grad():
    for kind in ("train", "gap", "si"):
        for b in tr.load(data, kind, True):
            eps = b["eps"][None].cuda().float()
            prof = s.profile(b["waves"])[None]
            T = sv.classical(eps, P)
            o = dict(ref=b["o"][None].cuda(), yee20=b["o20"][None].cuda(), classical=s.orders(s.run(T, prof)))
            for name, net in NET.items():
                if isinstance(net, pe.PEDS):
                    o[name] = s.orders(s._solve(*[k.sqrt() for k in pe.inverse_edges(net(eps))], None, prof))
                else:
                    o[name] = s.orders(s.run(net(eps, T), prof))
            err = {k: sv.rel_error(v, o["ref"], [b["meta"]["n_hi"]]) for k, v in o.items() if k != "ref"}
            meta.append(dict(b["meta"], set=kind, valid=err["classical"][1][0].tolist(), error={k: e[0].tolist() for k, (e, _) in err.items()}))
            for k, v in o.items():
                out.setdefault(k, []).append(v[0].cpu().numpy().astype(np.complex64))
            out.setdefault("cut", []).append(b["eps"][:, b["eps"].shape[1] // 2].numpy().astype(np.float32))
        n = [m for m in meta if m["set"] == kind]
        print(kind, len(n), {k: round(100 * float(np.mean([np.array(m["error"][k])[m["valid"]].mean() for m in n])), 2) for k in n[0]["error"]}, flush=True)
np.savez_compressed(dst, meta=json.dumps(meta), lam=np.array(cm.LAMBDAS_NM), z_lo=cm.Z_LO_NM, z_mon=cm.MON_Z_NM, period=cm.PERIOD_NM,
                    **{k: np.array(v) for k, v in out.items()})
print("ALL DONE", flush=True)
