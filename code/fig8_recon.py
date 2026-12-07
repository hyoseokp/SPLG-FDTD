"""Fig. 8: Maxwell-constrained reconstruction of the fine field from the coarse one. Maps of |E_t|^2 at 540 nm in a
mid-layer plane: pattern, 20 nm reference, bilinear interpolation of the coarse field and the reconstruction, for a
random extruded layer (a-d) and a pair of bars with a 20 nm gap (f-i); (e) errors; (j) cut across the gap.
usage: python fig8_recon.py"""
import numpy as np

import figstyle as fs

fs.apply()
P = 2                                    # fine node plane z = 370 nm, inside the coarse cells
A = {k: (v[P] if np.ndim(v) == 3 else v) for k, v in fs.read_npz(fs.FIGDATA / "recon_seed0.npz").items()}
B = {k: (v[P] if np.ndim(v) == 3 else v) for k, v in fs.read_npz(fs.FIGDATA / "recon_gap20.npz").items()}
fig = fs.figure(88)
s, gap, x0 = 27, 3.0, 9
for r, (d, tag) in enumerate(((A, "random layer"), (B, "20 nm gap"))):
    y = 52 - r * 41
    vmax = np.percentile(d["truth"], 99.8)
    panels = [("eps", f"pattern, {tag}", "gray"), ("truth", "20 nm reference", "magma"),
              ("bilinear", f"bilinear, {100 * d['err'][0]:.1f}%", "magma"),
              ("schwarz", f"Maxwell-constrained, {100 * d['err'][2]:.1f}%", "magma")]
    for c, (k, title, cmap) in enumerate(panels):
        ax = fs.axes_mm(fig, x0 + c * (s + gap), y, s, s)
        im = ax.imshow(d[k], cmap=cmap, vmin=None if k == "eps" else 0, vmax=None if k == "eps" else vmax,
                       origin="lower", extent=(0, 2.4, 0, 2.4))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=fs.FS["tiny"], pad=1.5)
        fs.letter(fig, x0 + c * (s + gap) - 1, y + s + 5.5, "abcdfghi"[4 * r + c])
    cax = fs.axes_mm(fig, x0 + 4 * (s + gap) - 1.5, y, 1.6, s)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("$|E_t|^2$, 540 nm", fontsize=fs.FS["tiny"])
    cb.ax.tick_params(labelsize=fs.FS["tiny"])

ax = fs.axes_mm(fig, 148, 52, 33, s)
names = ["bilinear", "cells\nonly", "Maxwell-\nconstrained"]
x = np.arange(3)
ax.bar(x - 0.18, 100 * A["err"], 0.36, color=fs.META, label="random layer")
ax.bar(x + 0.18, 100 * B["err"], 0.36, color=fs.OURS, label="20 nm gap")
ax.set_xticks(x, names, fontsize=fs.FS["tiny"])
ax.set_ylabel("Error over the slab (%)")
ax.legend(loc="upper right")
fs.letter(fig, 138, 52 + s + 5.5, "e")

ax = fs.axes_mm(fig, 148, 11, 33, s)
t = B["truth"]
n = t.shape[0]
mid = slice(n // 2 - 3, n // 2 + 3)
row = int(np.argmax(t[:, mid].max(1)))
xs = (np.arange(n) + 0.5) * 2.4 / n
lo, hi = n // 2 - 25, n // 2 + 25
for k, lab, col, ls in (("truth", "20 nm reference", fs.INK, "-"), ("bilinear", "bilinear", fs.META, "--"),
                        ("schwarz", "Maxwell-constrained", fs.OURS, "-")):
    ax.plot(xs[lo:hi], B[k][row, lo:hi], ls, color=col, label=lab, lw=0.9)
ax.axvspan(1.19, 1.21, color=fs.GRID, lw=0)
ax.set_xlabel("$x$ (µm)")
ax.set_ylabel("$|E_t|^2$")
ax.set_ylim(0, 11)
ax.legend(loc="upper left", fontsize=fs.FS["tiny"])
fs.letter(fig, 138, 11 + s + 5.5, "j")
fs.save(fig, "fig8_recon")
