"""Fig. 5: exact gradients of the learned solver. (a) Reverse reconstruction: the forward pass records E and H on three
planes on each side of the lossless interior; the backward pass runs the interior backwards in time from the final
state and drives the transposed update. (b) Agreement of the CUDA forward fields and gradients with automatic
differentiation of an independent implementation (double precision). (c) Memory per coarse cell of a gradient.
usage: python fig5_adjoint.py"""
import numpy as np

import figstyle as fs

fs.apply()
M = fs.read_json(fs.FIGDATA / "session_measurements.json")
X, MEM = M["exactness_fp64"], M["memory_per_coarse_cell_bytes_rtx3060_9p6um"]

fig = fs.figure(62)
# (a) schematic of reverse reconstruction
cv = fs.Canvas(fig, 2, 6, 58, 48)
W0, W1 = 6, 52
layers = [(0, 6, fs.PALE["grey"], "CPML"), (6, 16, "#eef3f8", "silica"), (16, 25, "#cfdbea", "TiO$_2$ volume"),
          (25, 36, "white", "air"), (36, 42, fs.PALE["grey"], "CPML")]
for z0, z1, col, lab in layers:
    cv.rect(W0, z0 + 3, W1 - W0, z1 - z0, fc=col, ec=fs.LINE, lw=0.4)
    cv.text(W0 + 1.2, (z0 + z1) / 2 + 3, lab, size=fs.FS["tiny"], ha="left", color=fs.MUTED)
for z in (7.2, 8.0, 8.8, 37.2, 38.0, 38.8):
    cv.line([W0, W1], [z, z], color=fs.ADJ, lw=0.9)
cv.text(W1 + 0.8, 8.0, "record", size=fs.FS["tiny"], ha="left", color=fs.ADJ)
cv.text(W1 + 0.8, 38.0, "record", size=fs.FS["tiny"], ha="left", color=fs.ADJ)
cv.arrow((W1 - 16, 14), (W1 - 16, 30), color=fs.FWD, lw=0.7)
cv.text(W1 - 17, 22, "forward", size=fs.FS["tiny"], ha="right")
cv.arrow((W1 - 12, 30), (W1 - 12, 14), color=fs.REV, lw=0.7)
cv.text(W1 - 11, 22, "reverse", size=fs.FS["tiny"], ha="left", color=fs.REV)
cv.text((W0 + W1) / 2, 47, "lossless interior rebuilt backwards in time", size=fs.FS["tiny"], color=fs.INK)
fs.letter(fig, 1, 57, "a")

# (b) exactness
ax = fs.axes_mm(fig, 80, 9, 48, 46)
rows = [("extruded layer", X["extruded forward"], X["extruded gradient"]),
        ("octant tensors", X["octant forward"], X["octant gradient"]),
        ("two Lorentz poles", X["poles forward"], X["poles gradient"]),
        ("poles with $M$", X["poles+M forward"], X["poles+M gradient"]),
        ("reverse reconstruction", None, X["reverse reconstruction gradient (extruded)"]),
        ("reverse, octants", None, X["reverse reconstruction gradient (octant)"]),
        ("reverse, poles with $M$", None, X["reverse reconstruction gradient (poles+M)"]),
        ("fused preprocessing", X["classical kernel W"], X["classical kernel d/drho"])]
y = np.arange(len(rows))[::-1]
for yi, (lab, f, g) in zip(y, rows):
    if f is not None:
        ax.plot(f, yi + 0.15, "o", color=fs.OURS, ms=3.2)
    ax.plot(g, yi - 0.15, "s", color=fs.ADJ, ms=3.0)
ax.set_xscale("log")
ax.set_xlim(1e-17, 1e-10)
ax.set_yticks(y, [r[0] for r in rows], fontsize=fs.FS["small"])
ax.set_xlabel("Relative difference, double precision")
ax.plot([], [], "o", color=fs.OURS, ms=3.2, label="forward fields")
ax.plot([], [], "s", color=fs.ADJ, ms=3.0, label="gradient")
ax.legend(loc="upper right")
fs.letter(fig, 62, 57, "b")

# (c) memory per coarse cell
ax = fs.axes_mm(fig, 145, 9, 36, 46)
steps, planes = MEM["steps"], MEM["planes"]
record = steps * MEM["record planes"] * MEM["record fields"] * 4 / planes
history = steps * MEM["one solver state"]
bars = [("stored\nhistory", history, fs.REF), ("record\n(host)", record, fs.HOST), ("solver\npeak", MEM["solver backward peak"], fs.ADJ),
        ("forward\nstate", MEM["after solver forward"], fs.OURS)]
x = np.arange(len(bars))
ax.bar(x, [b[1] for b in bars], 0.62, color=[b[2] for b in bars])
for xi, (_, v, _) in zip(x, bars):
    ax.text(xi, v * 1.25, f"{v / 1024:.1f} kB" if v > 1000 else f"{v:.0f} B", ha="center", fontsize=fs.FS["tiny"])
ax.set_yscale("log")
ax.set_ylim(100, 3e5)
ax.set_xticks(x, [b[0] for b in bars], fontsize=fs.FS["tiny"])
ax.set_ylabel("Bytes per 60 nm cell")
fs.letter(fig, 136, 57, "c")
fs.save(fig, "fig5_adjoint")
