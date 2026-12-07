"""Radial slant of the layered SiN structure of a D4 lens design: the lateral offset between consecutive layers.
The quarter binary design is resampled on polar (r, phi) grids (phi in [0, 45 deg]); for each radial bin and each pair of
consecutive layers the radial shift s maximizing their cross-correlation (parabolic sub-pixel peak) is found; the slant
from the vertical is alpha = atan(s / t_layer), positive when the structure leans outward with height (light enters at
the bottom). Compared with the tilt of a mirror that turns a vertical ray towards the focus inside the silica,
alpha_m = theta_SiO2 / 2 with sin(theta_SiO2) = sin(atan(r / f)) / n_SiO2.
usage: python slant.py DESIGN_DIR [bin_um=0.5]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

D = Path(sys.argv[1])
BIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
a = json.load(open(D / "history.json"))["args"]
q = torch.load(D / "design.pt", map_location="cpu")["quarter_binary"][0].numpy().astype(np.float32)   # (Z, Lq, Lq)
R, f, nl = a["diam_um"] / 2, a["focal_um"], a["layers"]
H, h = a["H"] * 1e-3, 0.02
t_layer = H / nl
zc = ((np.arange(nl) + 0.5) * t_layer / h).astype(int)                  # mid-plane voxel index of each layer
r = np.arange(0, R, h)
phi = np.linspace(0, np.pi / 4, 96)
ix = np.clip((np.outer(np.cos(phi), r) / h).astype(int), 0, q.shape[-1] - 1)
iy = np.clip((np.outer(np.sin(phi), r) / h).astype(int), 0, q.shape[-1] - 1)
P = q[zc][:, iy, ix]                                                      # (layers, phi, r)
S = 12                                                                    # max shift (pixels) = 240 nm
edges = np.arange(0, R + 1e-9, BIN)
out = dict(r=[], alpha_deg=[], mirror_deg=[], shift_nm=[])
for b in range(len(edges) - 1):
    sel = np.where((r >= edges[b]) & (r < edges[b + 1]))[0]
    sel = sel[(sel >= S) & (sel < len(r) - S)]
    if len(sel) < 4:
        continue
    C = np.zeros(2 * S + 1)
    for k in range(nl - 1):
        A = P[k][:, sel] - P[k][:, sel].mean()
        for j, s in enumerate(range(-S, S + 1)):
            B = P[k + 1][:, sel + s]
            C[j] += (A * (B - B.mean())).sum()
    j = int(np.argmax(C))
    d = 0.0
    if 0 < j < 2 * S:
        d = 0.5 * (C[j - 1] - C[j + 1]) / (C[j - 1] - 2 * C[j] + C[j + 1])
    sh = (j - S + d) * h
    rc = 0.5 * (edges[b] + edges[b + 1])
    th = np.arcsin(np.sin(np.arctan(rc / f)) / 1.444)
    out["r"].append(float(rc))
    out["shift_nm"].append(float(sh * 1e3))
    out["alpha_deg"].append(float(np.degrees(np.arctan(sh / t_layer))))
    out["mirror_deg"].append(float(np.degrees(th / 2)))
print(f"{D.name}: {nl} layers of {t_layer * 1e3:.0f} nm")
for i in range(len(out["r"])):
    print(f"  r {out['r'][i]:5.2f}  shift/layer {out['shift_nm'][i]:6.1f} nm  slant {out['alpha_deg'][i]:6.1f} deg"
          f"  (mirror {out['mirror_deg'][i]:5.1f})")
json.dump(out, open(D / "slant.json", "w"), indent=1)
