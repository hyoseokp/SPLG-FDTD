"""Fig. 3: accuracy of the 60 nm schemes on 48 held-out SiN stacks 3.84 um high. (a) Mean error of the exit orders against
wavelength. (b) Mean error per stack type. (c) Error per volume, learned 60 nm against the corrected 20 nm grid. (d) Empirical
distribution over volumes and wavelengths.
usage: python fig3_accuracy.py"""
import numpy as np

import figstyle as fs

fs.apply()
base = fs.ROOT / "runs_pod" / "closure_sin"
E = fs.read_json(base / "eval.json")
Z = fs.read_npz(base / "eval_raw.npz")
lam = np.array(E["lambdas"])
fam = Z["families"].astype(str)
stack = np.array([f.split("-")[0] for f in fam])
SCH = (("classical_60nm", "classical 60 nm", fs.META, "--"), ("yee20", "corrected 20 nm", fs.HOST, "-"),
       ("learned", "learned 60 nm", fs.OURS, "-"), ("yee10", "corrected 10 nm", fs.REF, "-"))
fig = fs.figure(94, width_mm=120)                                  # 2 x 2, panels 4:3
POS = {"a": (12, 57), "b": (70, 57), "c": (12, 9.5), "d": (70, 9.5)}
W, H = 44, 33
LET = {"a": (1, 91.5), "b": (59, 91.5), "c": (1, 45), "d": (59, 45)}

ax = fs.axes_mm(fig, *POS["a"], W, H)
for k, lab, col, ls in SCH:
    ax.plot(lam, 100 * Z[k].mean(0), ls, color=col, label=lab)
ax.axvspan(420, 670, color=fs.GRID, lw=0, zorder=0)
ax.set(xlabel="Wavelength (nm)", ylabel="Mean error (%)", xlim=(410, 690), ylim=(0, 38))
ax.legend(loc="upper right")
fs.letter(fig, *LET["a"], "a")

ax = fs.axes_mm(fig, *POS["b"], W, H)
names = ["1x3840", "2x1920", "4x960", "8x480", "16x240", "mixed"]
x = np.arange(len(names))
for j, (k, lab, col, ls) in enumerate(SCH):
    v = [100 * Z[k][stack == n].mean() for n in names]
    ax.bar(x + (j - 1.5) * 0.2, v, 0.18, color=col)
ax.set_xticks(x, ["1", "2", "4", "8", "16", "mix"])
ax.set(xlabel="Layers of the stack", ylabel="Mean error (%)", ylim=(0, 35))
fs.letter(fig, *LET["b"], "b")

ax = fs.axes_mm(fig, *POS["c"], W, H)
a, b = 100 * Z["yee20"].mean(1), 100 * Z["learned"].mean(1)
ax.plot([0, 30], [0, 30], color=fs.MUTED, lw=0.5)
ax.plot(a, b, "o", color=fs.OURS, ms=2.6, mfc="none", mew=0.6)
ax.set(xlabel="Error of corrected 20 nm (%)", ylabel="Error of learned 60 nm (%)", xlim=(0, 30), ylim=(0, 30))
ax.text(0.05, 0.95, f"{int((b < a).sum())} of {len(a)} below\nthe diagonal", transform=ax.transAxes, ha="left", va="top", fontsize=fs.FS["small"])
fs.letter(fig, *LET["c"], "c")

ax = fs.axes_mm(fig, *POS["d"], W, H)
for k, lab, col, ls in SCH:
    v = np.sort(100 * Z[k].ravel())
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, color=col)
ax.axhline(0.9, color=fs.MUTED, lw=0.5, ls=":")
ax.set(xlabel="Error, all cases (%)", ylabel="Cumulative fraction", xlim=(0, 50), ylim=(0, 1))
fs.letter(fig, *LET["d"], "d")
fs.save(fig, "fig3_accuracy")
in_band = (lam >= 420) & (lam <= 670)
for k, lab, *_ in SCH:
    print(lab, "all", round(100 * Z[k].mean(), 2), "p90", round(100 * np.quantile(Z[k], 0.9), 2), "band", round(100 * Z[k][:, in_band].mean(), 2),
          "420", round(100 * Z[k][:, 3].mean(), 1), "410", round(100 * Z[k][:, 0].mean(), 1), ">=600", round(100 * Z[k][:, lam >= 600].mean(), 1))
print("per-volume below diagonal", int((b < a).sum()), "of", len(a))
print("wavelengths learned < yee20", int((Z["learned"].mean(0) < Z["yee20"].mean(0)).sum()), "of", len(lam))
