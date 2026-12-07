"""Fig. 4: Maxwell-constrained reconstruction of the fine field. Maps of |E_t|^2 at 540 nm in a mid-layer plane:
20 nm reference, bilinear interpolation of the coarse field and the Schwarz reconstruction, for a random layer and
a pair of bars with a 20 nm gap; (d) error of the three reconstructions, (h) cut across the gap.
usage: python fig4_recon.py"""
import matplotlib.pyplot as plt
import numpy as np

import figstyle as fs

fs.apply()
P = 2                                    # fine node plane z = 370 nm, inside the coarse cells (z = 330 nm is a coarse node plane)
A = {k: (v[P] if np.ndim(v) == 3 else v) for k, v in np.load("../paper/figdata/recon_seed0.npz").items()}
B = {k: (v[P] if np.ndim(v) == 3 else v) for k, v in np.load("../paper/figdata/recon_gap20.npz").items()}
fig, axs = plt.subplots(2, 5, figsize=(180 * fs.MM, 74 * fs.MM), constrained_layout=True,
                        gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.25]))
for r, (d, tag) in enumerate(((A, "random layer"), (B, "20 nm gap"))):
    vmax = np.percentile(d["truth"], 99.8)
    panels = [("eps", f"pattern ({tag})", "gray"), ("truth", "20 nm reference", "magma"),
              ("bilinear", f"bilinear ({100 * d['err'][0]:.1f}%)", "magma"),
              ("schwarz", f"Maxwell-constrained ({100 * d['err'][2]:.1f}%)", "magma")]
    for c, (k, title, cmap) in enumerate(panels):
        ax = axs[r, c]
        im = ax.imshow(d[k], cmap=cmap, vmin=None if k == "eps" else 0, vmax=None if k == "eps" else vmax,
                       origin="lower", extent=(0, 2.4, 0, 2.4))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=5.5)
        fs.label(ax, "abcdfghi"[4 * r + c])
    fig.colorbar(im, ax=axs[r, 1:4], shrink=0.85, pad=0.01, label="$|E_t|^2$, 540 nm")

ax = axs[0, 4]
names = ["bilinear", "cells only", "Maxwell-\nconstrained"]
x = np.arange(3)
ax.bar(x - 0.18, 100 * A["err"], 0.36, color=fs.COLORS["k0n0"], label="random layer")
ax.bar(x + 0.18, 100 * B["err"], 0.36, color=fs.COLORS["learned"], label="20 nm gap")
ax.set_xticks(x, names, fontsize=5)
ax.set_ylabel("Error over the slab (%)")
ax.legend(fontsize=5)
fs.label(ax, "e")

ax = axs[1, 4]
t = B["truth"]
n = t.shape[0]
mid = slice(n // 2 - 3, n // 2 + 3)
row = int(np.argmax(t[:, mid].max(1)))                         # row through the brightest point of the gap
xs = (np.arange(n) + 0.5) * 2.4 / n
lo, hi = n // 2 - 25, n // 2 + 25
for k, lab, col, ls in (("truth", "20 nm reference", "k", "-"), ("bilinear", "bilinear", fs.COLORS["k0n0"], "--"),
                        ("schwarz", "Maxwell-constrained", fs.COLORS["learned"], "-")):
    ax.plot(xs[lo:hi], B[k][row, lo:hi], ls, color=col, label=lab, lw=0.8)
ax.axvspan(1.19, 1.21, color="0.85", lw=0)
ax.set_xlabel("$x$ (µm)")
ax.set_ylabel("$|E_t|^2$")
ax.legend(fontsize=4.8, loc="upper left")
fs.label(ax, "j")
fig.savefig("../paper/fig4_recon.pdf")
fig.savefig("../paper/fig4_recon.png", dpi=300)
print("saved", row)
