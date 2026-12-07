"""Fig. 4: extruded silicon nitride layers as a special case. (a) Mean error of the exit orders on 94 held-out layers
against wavelength; (b) mean error on the held-out 2.4 um layers and on 24 layers with a 3.6 um period; (c) error of
the learned 60 nm scheme against that of the 20 nm grid for 22 canonical shapes; (d) focal efficiency of a 16 um lens
designed on the learned grid, predicted by it and recomputed by our 20 nm solver and by TorchFDTD.
usage: python fig4_extruded.py"""
import numpy as np

import figstyle as fs

fs.apply()
R = fs.PODRUNS / "runs"
E = fs.read_json(R / "closure_v2" / "eval.json")
B = fs.read_json(R / "closure_v2" / "eval_big.json")
C = fs.read_json(R / "closure_v2" / "eval_canonical.json")
V = fs.read_json(R / "lens16_v2" / "verify.json")
SCH = [("staircase", "staircase 60 nm", fs.SCHEME["staircase"]), ("full_subpixel", "subpixel 60 nm", fs.META),
       ("K0N0_full_subpixel", "$K_0$, $N_0$ 60 nm", fs.SCHEME["k0n0"]), ("yee20", "Yee 20 nm", fs.HOST),
       ("learned", "learned 60 nm", fs.OURS), ("yee10", "Yee 10 nm", fs.REF)]

fig = fs.figure(58)
y0, h = 9, 40
ax = fs.axes_mm(fig, 12, y0, 36, h)
lam = np.array(E["lambdas"])
for k, lab, col in SCH:
    ax.semilogy(lam, 100 * np.array(E["summary"][k]["mean_per_lambda"]), "-o", ms=2.2, color=col, label=lab)
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Error of the exit orders (%)")
ax.set_ylim(0.4, 3000)
ax.legend(loc="upper right", fontsize=fs.FS["tiny"], ncol=2, columnspacing=0.6, handlelength=1.0)
fs.letter(fig, 1, y0 + h + 3, "a")

ax = fs.axes_mm(fig, 60, y0, 30, h)
keys = [("K0N0_full_subpixel", fs.SCHEME["k0n0"]), ("yee20", fs.HOST), ("learned", fs.OURS), ("yee10", fs.REF)]
x = np.arange(2)
for i, (k, col) in enumerate(keys):
    ax.bar(x + (i - 1.5) * 0.2, [100 * E["summary"][k]["mean"], 100 * B["summary"][k]["mean"]], 0.2, color=col)
ax.set_yscale("log")
ax.set_xticks(x, ["2.4 µm\nheld out", "3.6 µm\nperiod"])
ax.set_ylabel("Mean error (%)")
ax.set_ylim(0.8, 60)
fs.letter(fig, 50, y0 + h + 3, "b")

ax = fs.axes_mm(fig, 102, y0, 34, h)
shapes = list(C["learned"].keys())
el = np.array([100 * np.mean(C["learned"][s]) for s in shapes])
ey = np.array([100 * np.mean(C["yee20"][s]) for s in shapes])
grp = {"film": fs.REF, "grat": fs.META, "tilt": fs.HOST, "gap": fs.OURS, "disc": fs.ADJ, "ring": fs.ADJ, "post": fs.ERR}
for s, a, b in zip(shapes, ey, el):
    col = next(v for k, v in grp.items() if s.startswith(k))
    ax.plot(a, b, "o", ms=3.0, color=col, mec="white", mew=0.3)
ax.plot([0.5, 20], [0.5, 20], "--", color=fs.LINE, lw=0.7, zorder=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.6, 15)
ax.set_ylim(0.6, 15)
ax.set_xlabel("Error, Yee 20 nm (%)")
ax.set_ylabel("Error, learned 60 nm (%)")
for k, lab in (("film", "films"), ("grat", "gratings"), ("tilt", "tilted stripes"), ("gap", "gaps"), ("disc", "discs, rings"),
               ("post", "post lattices")):
    ax.plot([], [], "o", ms=3.0, color=grp[k], label=lab)
ax.legend(loc="upper left", fontsize=fs.FS["tiny"])
fs.letter(fig, 92, y0 + h + 3, "c")

ax = fs.axes_mm(fig, 148, y0, 33, h)
lams = [450, 540, 635]
x = np.arange(3)
for i, (k, lab, col) in enumerate((("predicted_binary", "learned 60 nm", fs.OURS), ("yee20_cuda", "Yee 20 nm", fs.HOST),
                                    ("torchfdtd_20nm", "TorchFDTD 20 nm", "#9aa3ab"))):
    ax.bar(x + (i - 1) * 0.26, V[k], 0.26, color=col, label=lab)
ax.set_xticks(x, [f"{l} nm" for l in lams])
ax.set_ylabel("Focal efficiency, 16 µm lens")
ax.set_ylim(0, 1.0)
ax.legend(loc="upper left", fontsize=fs.FS["tiny"])
fs.letter(fig, 138, y0 + h + 3, "d")
fs.save(fig, "fig4_extruded")
