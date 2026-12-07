"""Straight-through (column) group delay of a D4 lens design versus the delivered one (group_delay.py).
Each 20 nm column of the binary design is treated as a vertical stack of SiN and SiO2: its delay relative to the
centre is L_col(r) = H dn_g [f(0) - f(r)], f the SiN fill of the column, dn_g the band-averaged group-index contrast
(the single-pass bound is the case f(0) = 1, f(r) = 0). Ring averages over the same rings as group_delay.py; a delivered
delay above L_col means the stack delays light by more than vertical transit through its local material.
usage: python column_delay.py DESIGN_DIR [dx_nm=20]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

D = Path(sys.argv[1])
dx = int(sys.argv[2]) if len(sys.argv) > 2 else 20
a = json.load(open(D / "history.json"))["args"]
gd = json.load(open(D / f"group_delay_{dx}nm.json"))
q = torch.load(D / "design.pt", map_location="cpu")["quarter_binary"][0].float().mean(0).numpy()   # (Lq, Lq) fill
R, H = a["diam_um"] / 2, a["H"] * 1e-3
dng = gd["bound"] / H
x = (np.arange(q.shape[-1]) + 0.5) * 0.02
rs = np.sqrt(np.add.outer(x ** 2, x ** 2))
f0 = q[rs < 1.0].mean()
Lc = H * dng * (f0 - q)
edges = np.linspace(0, R, 11)
col = [float(Lc[(rs >= edges[j]) & (rs < edges[j + 1])].mean()) for j in range(10)]
fill = [float(q[(rs >= edges[j]) & (rs < edges[j + 1])].mean()) for j in range(10)]
print(f"{D.name}: centre fill {f0:.2f}, bound {gd['bound']:.2f} um")
for j in range(10):
    print(f"  r {gd['r'][j]:5.2f}  fill {fill[j]:.2f}  column {col[j]:5.2f}  delivered {gd['delivered'][j]:5.2f}"
          f"  required {gd['required'][j]:5.2f}")
json.dump(dict(r=gd["r"], fill=fill, column=col, centre_fill=float(f0)), open(D / f"column_delay_{dx}nm.json", "w"), indent=1)
