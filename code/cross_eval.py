"""Cross-evaluation of a designed binary TiO2 lens layout: focal efficiency per wavelength from the learned 60 nm model
and from the classical 60 nm model, against the full-wave checks of verify.json (Yee 20 nm, and Richardson when
present). A layout that was not optimized on a model tests that model's accuracy without optimizer exploitation.
usage: python cross_eval.py DESIGN_DIR CLOSURE.pt"""
import json
import os
import sys
from pathlib import Path

D = Path(sys.argv[1])
H_ = json.load(open(D / "history.json"))
a = H_["args"]
os.environ["LH_PERIOD_NM"] = str(H_["L_nm"])
os.environ["LH_LAMBDAS_NM"] = a["lam"]
os.environ["LH_TIO2_H"], os.environ["LH_TIO2_T_FS"] = str(a["H"]), str(a["T_fs"])

import numpy as np   # noqa: E402
import torch         # noqa: E402

import tio2          # noqa: E402
tio2.install(a["H"], a["T_fs"])
import common as cm  # noqa: E402
from engine import cu  # noqa: E402
import lens_eval as le  # noqa: E402
import train_tio2 as tt  # noqa: E402

dev = "cuda"
co = tt.Coarse(dev)
ar = json.load(open(Path(sys.argv[2]).with_name("args.json")))
net = tt.ClosureTiO2(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
net.load_state_dict(torch.load(sys.argv[2], map_location=dev))
rho = torch.tensor(np.load(D / "rho_binary.npy").astype(np.float32), device=dev)[None]
act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
L_um = H_["L_nm"] * 1e-3
li = list(range(len(cm.LAMBDAS_NM)))
out = {}
with torch.no_grad():
    for name, nn_ in (("learned_60nm", net), ("classical_60nm", None)):
        T, W = co.classical(rho)
        if nn_ is not None:
            T, W = tt.apply_closure(nn_, rho, T, W, co.eps_inf)
        E = cu.run(co.cy, T, W=list(W), active=act)[0]
        c = le.orders(E, 0.06, L_um) / co.e_ref[:, None, None, None]
        out[name] = [round(float(v), 4) for v in le.fom_from_orders(c, torch.ones(len(li), device=dev), li, a["diam_um"],
                                                                    a["focal_um"], L_um)]
v = json.load(open(D / "verify.json"))
print(D.name, "(designed with", "classical model)" if a.get("no_closure") else "learned closure)")
print("  lambda      ", cm.LAMBDAS_NM)
for k in ("learned_60nm", "classical_60nm"):
    print(f"  {k:12s}", out[k])
print("  yee20       ", [round(x, 4) for x in v["yee20"]])
if "richardson_20_10" in v:
    print("  richardson  ", [round(x, 4) for x in v["richardson_20_10"]])
json.dump(dict(out, yee20=v["yee20"], richardson=v.get("richardson_20_10")), open(D / "cross_eval.json", "w"), indent=1)
