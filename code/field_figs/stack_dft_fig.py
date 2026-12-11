"""Draft panels for Fig. 3 (harmonic view): the per-wavelength DFT of Ex on the x-z slice (y = 1.2 um) of the held-out
stack with the largest classical-minus-learned exit-order error gap (stack_fields.py --dft-lams), at the blue end of
the band where the coarse-grid phase error is largest: reference (Richardson of the 10 and 20 nm DFT fields), learned
60 nm, classical 60 nm, corrected 20 nm, and differences on the same colour scale; (c) phase of the zeroth lateral
order (plane mean of Ex) of each scheme relative to the reference along z.
Common footing: harmonic fields normalized by each grid's incident exit field (as the exit orders of the paper), x
band limit to the 60 nm Nyquist band for the differences (to the 20 nm band for the reference display), z on the
shared node planes. Numbers: stack_dft_numbers.json.
usage: python stack_dft_fig.py [--seed 240]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
from stack_common import Stack, WIN, H_STACK, TOP, MON  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=240)
a = ap.parse_args()
D = fs.ROOT / "runs" / "field_figs"
S = Stack(D, a.seed)
G = S.G
lam = [float(v) for v in G[60]["dft_lam_nm"]]
EV = json.load(open(fs.ROOT / "runs_pod" / "closure_sin" / "eval.json"))
Z = np.load(fs.ROOT / "runs_pod" / "closure_sin" / "eval_raw.npz")

# rank of the stack among the 48 held-out stacks by classical - learned mean exit-order error
seeds = []
for p in sorted((fs.ROOT / "data_sin").glob("shard_*.npz")):
    seeds += list(np.load(p)["seed"])
seeds = np.array(seeds)
va = np.flatnonzero(seeds % 10 == 0)[:48]
gap = Z["classical_60nm"].mean(1) - Z["learned"].mean(1)
iv = int(np.flatnonzero(seeds[va] == a.seed)[0])
lam_all = np.array(EV["lambdas"])
nums = dict(seed=a.seed, family=S.family, gap_rank_of_48=int((gap > gap[iv]).sum() + 1),
            exit_order_error_mean={k: float(Z[k][iv].mean()) for k in ("learned", "classical_60nm", "yee20", "yee10")},
            exit_order_error_at={f"{v:g}": {k: float(Z[k][iv][int(np.argmin(np.abs(lam_all - v)))]) for k in
                                            ("learned", "classical_60nm", "yee20", "yee10")} for v in lam},
            learned_le_yee20=bool(Z["learned"][iv].mean() <= Z["yee20"][iv].mean()), gap=float(gap[iv]),
            run_info={str(dx): json.loads(str(G[dx]["info"])) for dx in (60, 20, 10)}, per_lambda={})
k60, z60 = S.planes(60, 60)
_, z20 = S.planes(20, 20)
win = (z60 >= WIN[0]) & (z60 <= WIN[1])
above = (z60 >= H_STACK) & (z60 <= WIN[1])
C60 = S.set(lambda dx, nm: G[dx][f"dftxz_{nm}"], 40, 60, real=False)          # (lam, P60, 40) complex
C20 = S.set(lambda dx, nm: G[dx][f"dftxz_{nm}"], 120, 20, real=False)
SCH = (("learned60", "learned 60 nm", fs.OURS), ("classical60", "classical 60 nm", fs.META), ("yee20", "corrected 20 nm", fs.HOST))
for j, lv in enumerate(lam):
    R = C60["ref"][j]
    rec = {}
    for nm in ("learned60", "classical60", "yee20", "yee10"):
        d = C60[nm][j] - R
        rel = lambda m: float(np.sqrt((np.abs(d[m]) ** 2).sum() / (np.abs(R[m]) ** 2).sum()))
        rec[nm] = dict(rel_l2_slice_window=rel(win), rel_l2_slice_above_stack=rel(above))
    nums["per_lambda"][f"{lv:g}"] = rec
json.dump(nums, open(D / "stack_dft_numbers.json", "w"), indent=1)
print(json.dumps(nums["per_lambda"], indent=0)[:3000])
print("rank", nums["gap_rank_of_48"], "gap", nums["gap"])

# ---------------------------------------------------------------- figure
fs.apply()
fig = fs.figure(165)
PW, PH, GX = 19.5, 50.0, 2.6
X0 = 12.0
COLS = [("ref", "reference", fs.INK), ("learned60", "learned\n60 nm", fs.OURS), ("classical60", "classical\n60 nm", fs.META),
        ("yee20", "corrected\n20 nm", fs.HOST), ("d_learned60", "learned\n$-$ ref.", fs.OURS),
        ("d_classical60", "classical\n$-$ ref.", fs.META), ("d_yee20", "20 nm\n$-$ ref.", fs.HOST)]
x40, x120 = (np.arange(40) + 0.5) * 0.06, (np.arange(120) + 0.5) * 0.02
for j, lv in enumerate(lam):
    y0 = 105 - j * (PH + 9)
    vmax = float(np.quantile(np.abs(np.real(C60["ref"][j][win])), 0.995))
    for c, (key, lab, col) in enumerate(COLS):
        xg = X0 + c * (PW + GX) + (4.0 if c >= 4 else 0)
        ax = fs.axes_mm(fig, xg, y0, PW, PH)
        if key == "ref":
            img, zz, xx = C20["ref"][j], z20, x120
        elif key.startswith("d_"):
            img, zz, xx = C60[key[2:]][j] - C60["ref"][j], z60, x40
        else:
            img, zz, xx = C60[key][j], z60, x40
        zz = zz * 1e-3
        dz, dx_ = zz[1] - zz[0], xx[1] - xx[0]
        im = ax.imshow(np.real(img) / vmax, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest",
                       extent=(xx[0] - dx_ / 2, xx[-1] + dx_ / 2, zz[0] - dz / 2, zz[-1] + dz / 2))
        for zl, ls in ((0, "-"), (H_STACK, "-"), (TOP, ":"), (MON, "--")):
            ax.axhline(zl * 1e-3, color="0.25", lw=0.4, ls=ls)
        ax.set(xlim=(0, 2.4), ylim=(WIN[0] * 1e-3, WIN[1] * 1e-3))
        ax.set_xticks([0.4, 2.0])
        if j == len(lam) - 1:
            ax.set_xlabel("$x$ (μm)", labelpad=1)
        else:
            ax.set_xticklabels([])
        if c == 0:
            ax.set_ylabel(f"{lv:.0f} nm\n$z$ (μm)", labelpad=1)
        else:
            ax.set_yticklabels([])
        if j == 0:
            ax.set_title(lab, fontsize=fs.FS["tiny"], color=col, pad=2, linespacing=1.0)
        if key.startswith("d_"):
            r = nums["per_lambda"][f"{lv:g}"][key[2:]]["rel_l2_slice_window"]
            ax.text(0.5, 0.985, f"{100 * r:.0f}%", transform=ax.transAxes, ha="center", va="top", fontsize=fs.FS["tiny"],
                    color=col, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5))
cax = fs.axes_mm(fig, X0 + 7 * (PW + GX) + 4.0 + 0.5, 105 - (PH + 9), 1.5, 2 * PH + 9)
cb = fig.colorbar(im, cax=cax)
cb.set_label("Re $E_x(\\lambda)$ / 99.5th pct. of reference (same scale for differences)", fontsize=fs.FS["tiny"], labelpad=1)
cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
fs.letter(fig, 1, 105 + PH + 7.5, "a")
fs.letter(fig, X0 + 4 * (PW + GX) + 1.0, 105 + PH + 7.5, "b")
ax = fs.axes_mm(fig, 14, 10, 110, 26)
for k, lab, col, ls in (("learned", "learned 60 nm", fs.OURS, "-"), ("classical_60nm", "classical 60 nm", fs.META, "--"),
                        ("yee20", "corrected 20 nm", fs.HOST, "-"), ("yee10", "corrected 10 nm", fs.REF, "-")):
    ax.plot(lam_all, 100 * Z[k][iv], ls, color=col, label=lab)
for lv in lam:
    ax.axvline(lv, color="0.5", lw=0.4, ls=":")
ax.set(xlim=(405, 695), ylim=(0, 55), xlabel="Wavelength (nm)", ylabel="exit-order error\nof this stack (%)")
ax.legend(loc="upper right", ncol=2, fontsize=fs.FS["tiny"])
em = nums["exit_order_error_mean"]
fig.text(130 / 183, 23 / 165, f"held-out stack {a.seed} ({S.family})\nrank {nums['gap_rank_of_48']} of 48 by classical $-$ learned\n"
         f"mean error: learned {100 * em['learned']:.1f}%,\nclassical {100 * em['classical_60nm']:.1f}%, "
         f"corrected 20 nm {100 * em['yee20']:.1f}%", fontsize=fs.FS["tiny"], va="center", ha="left", color=fs.MUTED, linespacing=1.3)
fs.letter(fig, 1, 39, "c")
for ext, kw in (("pdf", dict(dpi=fs.RASTER_DPI)), ("png", dict(dpi=300))):
    fig.savefig(D / f"field_stack_dft.{ext}", format=ext, **kw)
print("saved", D / "field_stack_dft")
