"""Copy of a D4 lens design embedded in a cell with another lateral margin (the layout outside the lens disk is silica, so the quarter is
cropped or padded), for evaluating designs made with different margins in the same cell: design.pt and history.json with the new margin.
usage: python remargin.py DESIGN_DIR OUT_DIR MARGIN_UM"""
import json
import math
import sys
from pathlib import Path

import torch

D, OUT, M = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
h = json.load(open(D / "history.json"))
a = h["args"]
L_nm = int(math.ceil((a["diam_um"] + 2 * M) * 1000 / 120)) * 120
Lq = L_nm // 40
d = torch.load(D / "design.pt", weights_only=False)
q, t = d["quarter_binary"], d["theta"]
if q.shape[-1] >= Lq:
    assert Lq * 0.02 >= a["diam_um"] / 2 and int(q[..., Lq:, :].sum() + q[..., :, Lq:].sum()) == 0
    q, t = q[..., :Lq, :Lq].contiguous(), t[..., :Lq, :Lq].contiguous()
else:
    p = Lq - q.shape[-1]
    q, t = torch.nn.functional.pad(q, (0, p, 0, p)), torch.nn.functional.pad(t, (0, p, 0, p))
torch.save(dict(d, quarter_binary=q, theta=t), OUT / "design.pt")
h["args"] = dict(a, margin_um=M, remargin_of=str(D))
h["L_nm"] = L_nm
json.dump(h, open(OUT / "history.json", "w"))
print(OUT, "margin", M, "L_nm", L_nm, "quarter voxels", Lq)
