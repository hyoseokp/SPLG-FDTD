"""Measured length scales and fill of the binary lens layouts: for every lens of lens_table.json, the share of SiN and of silica voxels inside
the aperture that lie in features narrower than a given width (voxels removed by a morphological opening with a disk of that diameter, which
also trims convex corners slightly), and the SiN fill by radius. Writes paper/figdata/layout_stats.json.
usage: python layout_stats.py"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
T = json.load(open(ROOT / "paper" / "figdata" / "lens_table.json"))
VOX = 0.02


def disk(diam_vox):
    r = diam_vox / 2
    n = int(np.ceil(r))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return x ** 2 + y ** 2 <= r ** 2 + 1e-9


def unfold(q):
    return np.concatenate([q[::-1], q], 0)[:, :]


out = []
for r in T:
    d = ROOT / "runs_pod" / r["path"]
    q = torch.load(d / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"].numpy().astype(bool)
    q = q.reshape(-1, *q.shape[-2:])
    nv, ny, nx = q.shape
    step = nv // r["layers"]
    layers = q[step // 2::step][:r["layers"]]
    full = np.concatenate([layers[:, ::-1, :], layers], 1)
    full = np.concatenate([full[:, :, ::-1], full], 2)
    ny2, nx2 = full.shape[1:]
    yy, xx = np.mgrid[:ny2, :nx2]
    rad = np.hypot(xx - (nx2 - 1) / 2, yy - (ny2 - 1) / 2) * VOX
    ap = rad <= r["D"] / 2
    core = rad <= r["D"] / 2 - 0.2
    res = {}
    for w in (60, 100):
        se = disk(w / 20)
        sol, voi = [], []
        for L in full:
            pad = 10
            A = np.pad(L & ap, pad, constant_values=False)
            V = np.pad(~L | ~ap, pad, constant_values=True)
            oa = ndi.binary_opening(A, se)[pad:-pad, pad:-pad]
            ov = ndi.binary_opening(V, se)[pad:-pad, pad:-pad]
            sol.append((L & core & ~oa).sum() / max((L & core).sum(), 1))
            voi.append((~L & core & ~ov).sum() / max((~L & core).sum(), 1))
        res[f"sin_below_{w}"] = float(np.mean(sol))
        res[f"silica_below_{w}"] = float(np.mean(voi))
    edges = np.linspace(0, r["D"] / 2, 11)
    prof = [float(full[:, (rad >= edges[j]) & (rad < edges[j + 1])].mean()) for j in range(10)]
    row = dict(case=r["case"], layers=r["layers"], arm=r["arm"], shape=[int(v) for v in (nv, ny, nx)], fill=float(full[:, ap].mean()), fill_by_radius=prof, **res)
    out.append(row)
    print(r["case"], r["layers"], r["arm"][:2], f"fill {row['fill']:.2f} [{min(prof):.2f}, {max(prof):.2f}]",
          " ".join(f"{k.replace('_below_', '<')} {100 * v:.1f}" for k, v in res.items()), flush=True)
json.dump(out, open(ROOT / "paper" / "figdata" / "layout_stats.json", "w"), indent=1)
