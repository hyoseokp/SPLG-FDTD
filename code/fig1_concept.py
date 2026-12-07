"""Fig. 1: device and scheme. (a) The volumetric SiN lens to scale (cross-section of the 16-layer design, D = 10 um, H = 1.92 um) and the
rays that must arrive together at the focus. (b) Yee cell: exact incidence and the Hodge operators. (c) Learned scheme and exact adjoint.
(d) Structure kept for every network output. (e) Cells, steps and measured time relative to the 20 nm reference grid.
usage: python fig1_concept.py"""
import json

import matplotlib
import numpy as np
import torch

import figstyle as fs

fs.apply()
T = fs.read_json(fs.FIGDATA / "lens_table.json")
L16 = next(r for r in T if r["case"] == "D10, H 1.92" and r["layers"] == 16 and r["arm"] == "learned")
BN = fs.ROOT / "runs_pod" / "bench_sin" / "out2" / "bench_sin_H3840.json"
fig = fs.figure(100)

# (a) the lens to scale
ax = fs.axes_mm(fig, 7, 55, 54, 39)
q = torch.load(fs.ROOT / "runs_pod" / L16["path"] / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"][0].numpy()
full = np.concatenate([q[:, :, ::-1], q], 2)
full = np.concatenate([full[:, ::-1], full], 1)
n = full.shape[-1]
ext = n * 0.02 / 2
sl = full[:, n // 2].astype(float)
H, clad, D, f = 1.92, 0.6, L16["D"], L16["f"]
ax.set(xlim=(-6.12, 6.12), ylim=(-1.0, H + clad + f + 0.9))
ax.axhspan(-1.0, H + clad, color="#eef1f4", lw=0, zorder=0)
ax.imshow(np.ma.masked_equal(sl, 0), cmap=matplotlib.colors.ListedColormap([fs.OURS]), origin="lower", extent=(-ext, ext, 0, H), aspect="auto", zorder=1, vmin=0, vmax=1, interpolation="nearest")
top = H + clad
fz = top + f
for x0 in (-5, -2.8, 0, 2.8, 5):
    ax.plot([x0, x0], [-0.95, 0], color=fs.ERR, lw=0.5, zorder=2)
    ax.plot([x0, 0], [top, fz], color=fs.ERR, lw=0.5, zorder=2)
ax.plot(0, fz, "o", color=fs.ERR, ms=2.2, zorder=3)
ax.annotate("", xy=(-5.0, -0.55), xytext=(5.0, -0.55), arrowprops=dict(arrowstyle="<->", lw=0.5, color=fs.INK, shrinkA=0, shrinkB=0))
ax.text(0, -0.5, "$D$ = 10 μm", fontsize=fs.FS["small"], ha="center", va="bottom", bbox=dict(fc="#eef1f4", ec="none", pad=0.4))
ax.text(5.5, H / 2, "$H$", fontsize=fs.FS["small"], ha="left", va="center")
ax.text(-5.95, top - 0.3, "SiO$_2$", fontsize=fs.FS["small"], va="center", ha="left")
ax.text(-5.95, top + 0.45, "air", fontsize=fs.FS["small"], va="center", ha="left")
ax.text(0.45, fz + 0.1, "focus", fontsize=fs.FS["small"], va="center", ha="left")
ax.text(3.2, top + 2.6, "$f$ = 5.1 μm\nNA 0.7", fontsize=fs.FS["small"], va="center", ha="left")
ax.set_xlabel("$x$ (μm)", labelpad=1)
ax.set_ylabel("$z$ (μm)", labelpad=1)
fs.letter(fig, 1, 96, "a")

# (b) Yee cell
cv = fs.Canvas(fig, 2, 2, 60, 42)
o, a, d = np.array([14.0, 8.0]), 18.0, np.array([7.0, 5.0])
F_ = [o, o + [a, 0], o + [a, a], o + [0, a]]
Bk = [p + d for p in F_]
for P in (F_, Bk):
    cv.poly([tuple(p) for p in P], fc="none", ec=fs.LINE, lw=0.6)
for p, q_ in zip(F_, Bk):
    cv.line([p[0], q_[0]], [p[1], q_[1]], color=fs.LINE, lw=0.6)
n0 = o + [a, 0]
for vec, lab in (([-a * 0.55, 0], "$E_x$"), ([0, a * 0.55], "$E_z$"), (d * 0.55, "$E_y$")):
    cv.arrow(tuple(n0), tuple(n0 + vec), color=fs.OURS, lw=1.1, ms=6)
    cv.text(*(n0 + np.array(vec) * 1.2 + [0.5, 0.6]), lab, size=fs.FS["small"], color=fs.OURS)
cv.circle(*n0, 0.9, fc=fs.OURS, ec=fs.OURS)
cv.circle(*(o + [a / 2, a / 2]), 1.3, fc="white", ec=fs.ADJ, lw=0.8)
cv.text(*(o + [a / 2, a / 2]), "$H$", size=fs.FS["tiny"], color=fs.ADJ)
cv.ax.add_patch(matplotlib.patches.Wedge(tuple(n0), 4.4, 90, 180, fc=fs.PALE["ours"], ec="none", zorder=0))
cv.text(30, 37.5, "curl = incidence $C$, signed sums, exact on any grid", size=fs.FS["small"])
cv.text(30, 3.2, "metric = Hodge $K$, $N$, learned, symmetric positive definite", size=fs.FS["small"], color=fs.OURS)
cv.text(n0[0] + 4.0, n0[1] - 2.2, "octant tensor $T_o$", size=fs.FS["tiny"], color=fs.OURS, ha="left")
fs.letter(fig, 1, 44.5, "b")

# (c) pipeline
cv = fs.Canvas(fig, 66, 56, 116, 38)
boxes = [(1, "20 nm voxels\nof the stack", fs.PALE["grey"], fs.INK),
         (24.5, "classical octant\ntensors and\nCNN closure", fs.PALE["ours"], fs.OURS),
         (48, "$K=SK_0S+O$\npoles with $M$\n(passive)", fs.PALE["ours"], fs.OURS),
         (71.5, "60 nm leapfrog\nfused CUDA\nkernels", fs.PALE["ours"], fs.OURS),
         (95, "exit field,\nfocus, $J$", fs.PALE["grey"], fs.INK)]
for x, t, fill, ec in boxes:
    cv.rbox(x, 11, 20, 17, edge=ec, fill=fill, lw=0.6)
    cv.text(x + 10, 19.5, t, size=fs.FS["small"], color=fs.INK)
for x in (21, 44.5, 68, 91.5):
    cv.arrow((x + 0.2, 22.5), (x + 3.3, 22.5), color=fs.FWD, lw=0.7)
    cv.arrow((x + 3.3, 15.5), (x + 0.2, 15.5), color=fs.REV, lw=0.7)
cv.text(58, 5.5, "exact discrete adjoint by reverse reconstruction: $\\partial J/\\partial\\rho$ for every voxel", size=fs.FS["small"], color=fs.REV)
cv.text(58, 32.5, "forward: one broadband run gives all 51 wavelengths", size=fs.FS["small"], color=fs.FWD)
fs.letter(fig, 66, 96, "c")

# (d) structure kept
cv = fs.Canvas(fig, 66, 6, 66, 40)
cv.rbox(1, 3, 64, 33, edge=fs.LINE, fill="white", lw=0.5)
lines = ["discrete Gauss laws hold exactly", "energy of the lossless interior is conserved", "stability certified for every geometry",
         "update reversible in time, adjoint exact", "Lorentz poles passive with the coupling $M$"]
for i, t in enumerate(lines):
    cv.circle(5, 30.5 - i * 6.0, 0.8, fc=fs.OURS, ec=fs.OURS)
    cv.text(8, 30.5 - i * 6.0, t, size=fs.FS["small"], ha="left")
fs.letter(fig, 66, 46, "d")

# (e) cost relative to the 20 nm grid
ax = fs.axes_mm(fig, 152, 9, 29, 33)
if BN.exists():
    b = fs.read_json(BN)["rows"][0]
    cells, steps = b["yee20_cells"] / b["cells60"], b["yee20_steps"] / b["steps60"]
    vals = [("cells", 1 / cells), ("time steps", 1 / steps), ("cell updates", 1 / (cells * steps)),
            ("measured\nforward", b["learned60_forward_s"] / b["yee20_forward_s"]), ("measured\ngradient", b["learned60_gradient_s"] / b["yee20_gradient_s"])]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, [v for _, v in vals], 0.6, color=[fs.BLUES[1], fs.BLUES[1], fs.OURS, fs.ADJ, fs.ADJ])
    for yi, (_, v) in zip(y, vals):
        ax.text(v * 1.3, yi, f"1/{1 / v:.3g}", va="center", fontsize=fs.FS["tiny"])
    ax.set_xscale("log")
    ax.set_xlim(0.003, 6)
    ax.set_yticks(y, [t for t, _ in vals], fontsize=fs.FS["tiny"])
    ax.set_xlabel("Relative to the 20 nm grid", fontsize=fs.FS["small"])
else:
    fs.pending(ax, "bench")
fs.letter(fig, 134, 46, "e")
fs.save(fig, "fig1_concept")
