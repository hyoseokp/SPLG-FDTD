"""Fig. 5: single-domain lens design on the learned 60 nm grid. (a) binary 40 um layout with a magnified corner,
(b) objective history of the learned and the classical-operator designs, (c) focal efficiency predicted by the
60 nm model against full-wave verification, (d) cost of one gradient against the domain width.
usage: python fig5_lens.py RUNS_DIR BENCH_JSON"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

import figstyle as fs

fs.apply()
R = Path(sys.argv[1])
bench = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
load = lambda d, f: json.load(open(R / d / f)) if (R / d / f).exists() else None
hl, h0, h16 = load("lens40_v2", "history.json"), load("lens40_k0n0", "history.json"), load("lens16_v2", "history.json")
vl, v0, v16 = load("lens40_v2", "verify.json"), load("lens40_k0n0", "verify.json"), load("lens16_v2", "verify.json")
lam = [int(v) for v in hl["args"]["lam"].split(",")]
fig, axs = plt.subplots(1, 4, figsize=(180 * fs.MM, 50 * fs.MM), constrained_layout=True,
                        gridspec_kw=dict(width_ratios=[1.05, 1, 1, 1]))

ax = axs[0]
rho = np.load(R / "lens40_v2" / "rho_binary.npy").astype(float)
L = hl["L_nm"] * 1e-3
ax.imshow(rho, cmap="gray_r", origin="lower", extent=(-L / 2, L / 2, -L / 2, L / 2), interpolation="nearest")
ax.set_xlabel("$x$ (µm)")
ax.set_ylabel("$y$ (µm)")
ax.set_title(f"{hl['args']['diam_um']:.0f} µm lens, one domain", fontsize=6)
ins = inset_axes(ax, width="38%", height="38%", loc="upper right", borderpad=0.4)
ins.imshow(rho, cmap="gray_r", origin="lower", extent=(-L / 2, L / 2, -L / 2, L / 2), interpolation="nearest")
ins.set_xlim(8, 11)
ins.set_ylim(8, 11)
ins.set_xticks([])
ins.set_yticks([])
mark_inset(ax, ins, loc1=2, loc2=4, fc="none", ec="tab:red", lw=0.5)
fs.label(ax, "a")

ax = axs[1]
ax.plot([h["fom"] for h in hl["history"]], color=fs.COLORS["learned"], label="learned closure")
ax.plot([h["fom"] for h in h0["history"]], color=fs.COLORS["k0n0"], label="classical subpixel")
ax.set_xlabel("Design step")
ax.set_ylabel("Soft-min focal efficiency (model)")
ax.legend(fontsize=5)
fs.label(ax, "b")

ax = axs[2]
ax.plot([0, 1], [0, 1], color="0.6", lw=0.5, ls="--")
cols = {450: "#1f77b4", 540: "#2ca02c", 635: "#d62728"}
for h, v, mk, lab in ((hl, vl, "o", "learned, 40 µm"), (h0, v0, "D", "classical, 40 µm"), (h16, v16, "^", "learned, 16 µm")):
    if h is None or v is None:
        continue
    ref = v.get("richardson_20_10", v.get("torchfdtd_20nm", v.get("yee20_cuda")))
    for i, l in enumerate(lam):
        ax.scatter(h["binary_pred"][i], ref[i], marker=mk, s=14, facecolor="none" if mk == "D" else cols[l],
                   edgecolor=cols[l], lw=0.8, label=lab if i == 0 else None)
ax.set_xlabel("Predicted (60 nm model)")
ax.set_ylabel("Full-wave (TorchFDTD)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(fontsize=4.8, loc="upper left")
fs.label(ax, "c")

ax = axs[3]
if bench:
    r = bench["rows"]
    W = [b["L_um"] for b in r]
    ax.loglog(W, [b["forward_s"] + b["adjoint_s"] for b in r], "o-", color=fs.COLORS["learned"], label="learned 60 nm, gradient")
    t = [(b["L_um"], b["tfd20_forward_s"]) for b in r if "tfd20_forward_s" in b]
    if t:
        ax.loglog(*zip(*t), "s-", color=fs.COLORS["yee20"], label="TorchFDTD 20 nm, forward")
    ax.set_xlabel("Domain width (µm)")
    ax.set_ylabel("Wall time (s)")
    ax.legend(fontsize=5)
fs.label(ax, "d")
fig.savefig("../paper/fig5_lens.pdf")
fig.savefig("../paper/fig5_lens.png", dpi=300)
print("saved")
