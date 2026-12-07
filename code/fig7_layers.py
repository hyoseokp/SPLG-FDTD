"""Fig. 7 (old panels a, b, d; old c is in Supplementary Fig. delayerr, fig8_scaling.py): at equal height, more layers give a better broadband focus and a smaller group-delay error. (a) Fine-grid focal intensity
against the number of layers. (b) Delivered and required group delay across the aperture for 1, 4 and 16 layers (D = 10 um, H = 1.92 um,
learned). (c) Rms group-delay error against the number of layers. (d) Fine-grid focal intensity against the rms group-delay error of all
designs, with the band-averaged Strehl estimate of a Gaussian delay error.
usage: python fig7_layers.py"""
import numpy as np

import figstyle as fs

fs.apply()
T = fs.read_json(fs.FIGDATA / "lens_table.json")
MK = {"D10, H 3.84": "o", "D10, H 1.92": "s", "D20, H 3.84": "^", "D25, H 3.84": "D", "D30, H 3.84": "v"}
fig = fs.figure(48)                                                # 1 x 3, panels 4:3
XS = [12, 72, 0, 132]
W, H, B = 44, 33, 9.5
lb = lambda c: c.replace(", H ", ", $H$=")

ax = fs.axes_mm(fig, XS[0], B, W, H)
for case, m in MK.items():
    for arm, col, ls in (("classical", fs.META, "--"), ("learned", fs.OURS, "-")):
        rr = sorted((r for r in T if r["case"] == case and r["arm"] == arm), key=lambda r: r["layers"])
        if rr:
            ax.plot([r["layers"] for r in rr], [np.mean(r["fine"]) for r in rr], ls, marker=m, ms=2.6, color=col, lw=0.8, mfc=col if arm == "learned" else "none", mew=0.6)
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
ax.minorticks_off()
ax.set(xlabel="Layers at equal height", ylabel="Focal intensity / ideal lens", ylim=(0, 0.95))
ax.plot([], [], "-", color=fs.OURS, label="learned")
ax.plot([], [], "--", color=fs.META, label="classical")
ax.legend(loc="upper left")
fs.letter(fig, 1, 45.5, "a")

ax = fs.axes_mm(fig, XS[1], B, W, H)
pick = lambda case, nl, arm: next(r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == arm)
SH = {1: fs.BLUES[0], 4: fs.BLUES[1], 16: fs.BLUES[3]}
g16 = pick("D10, H 1.92", 16, "learned")["gd"]
rr_, req = np.array(g16["r"]), np.array(g16["required"])
tol = g16["tol_um"]
ax.fill_between(rr_, req - tol, req + tol, color=fs.GRID, lw=0, zorder=0)
ax.plot(rr_, req, ":", color=fs.INK, lw=0.8, label="required")
for nl, col in SH.items():
    g = pick("D10, H 1.92", nl, "learned")["gd"]
    off = g.get("free_offset_um", 0.0)
    ax.plot(g["r"], np.array(g["delivered"]) - off, "-", marker="o", ms=1.8, color=col, label=f"{nl} layer" + ("s" if nl > 1 else ""))
ax.axhline(g16["bound"], color=fs.ERR, lw=0.5, ls="--")
ax.text(0.15, g16["bound"] + 0.04, "single-pass estimate", fontsize=fs.FS["tiny"], color=fs.ERR, va="bottom")
ax.set(xlabel="Radius (μm)", ylabel="Group delay × c (μm)", xlim=(0, 5), ylim=(-0.8, 2.3))
ax.legend(loc="lower right", fontsize=fs.FS["tiny"])
fs.letter(fig, 61, 45.5, "b")

ax = fs.axes_mm(fig, XS[3], B, W, H)
lam = np.arange(420, 671, 5) * 1e-3
k = 2 * np.pi / lam
s = np.geomspace(0.03, 4, 100)
gauss, = ax.plot(s, [np.mean(np.exp(-((k - k.mean()) * v) ** 2)) for v in s], ":", color=fs.INK, lw=0.8)
for r in T:
    if r["gd"]:
        col = fs.OURS if r["arm"] == "learned" else fs.META
        ax.plot(r["gd"]["residual_rms_um"], np.mean(r["fine"]), MK[r["case"]], color=col, ms=2.6, mfc=col if r["arm"] == "learned" else "none", mew=0.6)
for c, m in MK.items():
    ax.plot([], [], m, color=fs.MUTED, ms=2.6, label=lb(c))
ax.set_xscale("log")
ax.set(xlabel="Rms delay error (μm)", ylabel="Focal intensity / ideal lens", xlim=(0.03, 8), ylim=(0, 0.95))
leg = ax.legend(loc="upper right", fontsize=fs.FS["tiny"], handletextpad=0.1, labelspacing=0.15, borderaxespad=0.2)
ax.add_artist(leg)
ax.legend([gauss], ["Gaussian estimate"], loc="lower left", fontsize=fs.FS["tiny"], handlelength=1.4, handletextpad=0.4)
fs.letter(fig, 121, 45.5, "c")
fs.save(fig, "fig7_layers")
