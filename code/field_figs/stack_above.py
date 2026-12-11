"""Above-the-stack view of the held-out stack (Fig. 3 draft panel and movie): the medium above the exit plane (air) is
homogeneous, so the field there follows exactly from each solver's exit-plane field. Each scheme's exit orders
(complex Fourier coefficients of Ex on the exit plane, normalized as in the paper; |m|, |n| <= 12) are propagated with
the exact angular spectrum onto a 10 nm display grid on the x-z plane y = 1.2 um, from the exit plane (z = 4.92 um)
up to 3 um above it, for the reference (Richardson of the 10 / 20 nm orders), learned 60 nm, classical 60 nm and
corrected 20 nm: same resolution in every panel, only the solver differs. No interpolation of solver samples.
Differences vs the reference on their own +-0.3 scale. Line cuts of |Ex|^2 at a fixed height.
Numbers (stack_above_numbers.json): relative L2 difference of the complex field over the displayed window, and the
paper's propagating-order error at that wavelength (eval_raw.npz).
usage: python stack_above.py [--seed 240] [--lams 420,450,550] [--no-movie]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
import movie_util as mu  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=240)
ap.add_argument("--lams", default="420,450", help="must be in dft_lam_nm of the slice runs (native strips)")
ap.add_argument("--zmax", type=float, default=3.0, help="um above the exit plane")
ap.add_argument("--dscale", type=float, default=0.3)
ap.add_argument("--no-movie", action="store_true")
ap.add_argument("--three", action="store_true", help="ref / learned 60 / classical 60 only")
ap.add_argument("--big", action="store_true", help="three enlarged field panels, no difference panels")
ap.add_argument("--fps", type=int, default=20)
ap.add_argument("--cycles", type=int, default=3)
ap.add_argument("--frames-per-cycle", type=int, default=40)
a = ap.parse_args()
t0 = time.time()
D = fs.ROOT / "runs" / "field_figs"
OUT = D / "movies"
G = {dx: np.load(D / f"stack_s{a.seed}_dx{dx}.npz") for dx in (60, 20, 10)}
LAM_ALL = np.array(json.load(open(fs.ROOT / "runs_pod" / "closure_sin" / "eval.json"))["lambdas"])
Zr = np.load(fs.ROOT / "runs_pod" / "closure_sin" / "eval_raw.npz")
seeds = []
for p in sorted((fs.ROOT / "data_sin").glob("shard_*.npz")):
    seeds += list(np.load(p)["seed"])
seeds = np.array(seeds)
iv = int(np.flatnonzero(seeds[np.flatnonzero(seeds % 10 == 0)[:48]] == a.seed)[0])
PERIOD, Y0, MON, TOP = 2.4, 1.2, 4.92, 4.44
o60, o20, o10 = G[60]["orders"], G[20]["orders"][0], G[10]["orders"][0]       # (B, F, 2, 25, 25) / (F, 2, 25, 25)
ORD = dict(ref=(4 * o10 - o20) / 3, learned60=o60[0], classical60=o60[1], yee20=o20)
lams = [float(v) for v in a.lams.split(",")]
LI = [int(np.argmin(np.abs(LAM_ALL - v))) for v in lams]
nk = o20.shape[-1]
m = np.r_[0:(nk + 1) // 2, nk - nk // 2:nk]
m = np.where(m > nk // 2, m - nk, m)                                           # signed order index (crop_orders layout)
K = 2 * np.pi * m / PERIOD
x = (np.arange(240) + 0.5) * 0.01
z = np.arange(0, a.zmax + 1e-9, 0.01)


def field(c, lam_nm):
    """c (2, nk, nk) [comp, y-order, x-order] -> Ex on (z, x) at y = Y0, z above the exit plane (um)."""
    k0 = 2 * np.pi / (lam_nm * 1e-3)
    kz = np.sqrt((k0 ** 2 - K[:, None] ** 2 - K[None, :] ** 2).astype(complex))
    kz = np.where(kz.imag < 0, -kz, kz)                                          # decaying evanescent orders
    cy = c[0] * np.exp(1j * K[:, None] * Y0)                                     # (ky, kx)
    gz = np.einsum("yk,zyk->zk", cy, np.exp(1j * kz[None] * z[:, None, None]))   # (z, kx)
    return gz @ np.exp(1j * K[:, None] * x[None, :])                            # (z, x)


NAMES = ("ref", "learned60", "classical60", "yee20")
F = {nm: [field(ORD[nm][li], LAM_ALL[li]) for li in LI] for nm in NAMES}
DL = [float(v) for v in G[60]["dft_lam_nm"]]
DI = [DL.index(round(LAM_ALL[li])) if round(LAM_ALL[li]) in DL else None for li in LI]
NAT = dict(ref=(10, G[10]["dftxz_yee10"]), learned60=(60, G[60]["dftxz_learned60"]),
           classical60=(60, G[60]["dftxz_classical60"]), yee20=(20, G[20]["dftxz_yee20"]))   # (nsel, nz, nx) at y = 1.2 um
ZS = (3.3, MON)                                                                  # native strip: top of stack .. exit plane
val = {}
for j, li in enumerate(LI):                                                      # propagated field at z=0 vs 10 nm slice at exit plane
    zn = G[10]["z_nodes"] * 1e-3
    k = int(np.argmin(np.abs(zn - MON)))
    e10 = NAT["ref"][1][DI[j], k]
    p10 = field(o10[li], LAM_ALL[li])[0]
    val[f"{LAM_ALL[li]:g}"] = float(np.linalg.norm(p10 - e10) / np.linalg.norm(e10))
nums = dict(seed=a.seed, family=str(G[60]["family"]), window=dict(y_um=Y0, z_above_exit_um=[0, a.zmax], display_grid_nm=10),
            note="angular-spectrum propagation of each solver's exit orders (|m|,|n|<=12); no interpolation of solver samples",
            per_lambda={}, validation_orders_vs_10nm_slice_at_exit_plane_relL2=val)
for j, li in enumerate(LI):
    R = F["ref"][j]
    rec = {}
    for nm, key in (("learned60", "learned"), ("classical60", "classical_60nm"), ("yee20", "yee20")):
        d = F[nm][j] - R
        rec[nm] = dict(rel_l2_above_exit_window=float(np.linalg.norm(d) / np.linalg.norm(R)),
                       paper_order_error_at_lambda=float(Zr[key][iv][li]))
    rec["yee10_paper_order_error_at_lambda"] = float(Zr["yee10"][iv][li])
    nums["per_lambda"][f"{LAM_ALL[li]:g}"] = rec
json.dump(nums, open(D / "stack_above_numbers.json", "w"), indent=1)
print(json.dumps(nums["per_lambda"], indent=0))
t_prep = time.time() - t0

import matplotlib  # noqa: E402
matplotlib.rcParams["animation.ffmpeg_path"] = mu.ffmpeg_path()
from matplotlib.animation import FFMpegWriter  # noqa: E402

fs.apply()
COLS = [("ref", "reference\n(Richardson 10/20 nm)", fs.INK), ("learned60", "learned 60 nm", fs.OURS),
        ("classical60", "classical 60 nm", fs.META), ("yee20", "corrected 20 nm", fs.HOST),
        ("d_learned60", "learned $-$ ref.", fs.OURS), ("d_classical60", "classical $-$ ref.", fs.META),
        ("d_yee20", "20 nm $-$ ref.", fs.HOST)]
if a.big:
    a.three = True
if a.three:
    COLS = [c for c in COLS if "yee20" not in c[0]]
if a.big:
    COLS = [c for c in COLS if not c[0].startswith("d_")]
ND = sum(not c[0].startswith("d_") for c in COLS)
SUF = "_big" if a.big else ("_3" if a.three else "")
ZC = 1.5                                                                         # line-cut height above the exit plane
kc = int(round(ZC / 0.01))


def build(movie):
    nl = len(lams)
    PW, PH, SH, GX, RG = (19.6 if not a.three else 27.0), 26.0, 9.0, 2.0, 9.0
    if a.big:
        PW, PH, SH, GX, RG = 50.0, 48.0, 14.0, 3.0, 10.0
    RH = PH + 0.8 + SH + RG
    H = 22 + nl * RH + (0 if movie else 34)
    fig = fs.figure(H)
    ytop = H - 14
    arts = []
    for j, lv in enumerate(lams):
        y0 = ytop - PH - j * RH
        vmax = float(np.abs(F["ref"][j]).max())
        for c, (key, lab, col) in enumerate(COLS):
            x0 = 13 + c * (PW + GX) + (4 if c >= ND else 0)
            ax = fs.axes_mm(fig, x0, y0, PW, PH)
            diff = key.startswith("d_")
            arr = (F[key[2:]][j] - F["ref"][j]) if diff else F[key][j]
            sc = vmax * (a.dscale if diff else 1.0)
            im = ax.imshow(np.real(arr) / sc, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                           extent=(0, PERIOD, MON, MON + a.zmax), interpolation="nearest")
            arts.append((im, arr / sc))
            if not movie:
                ax.axhline(MON + ZC, color="0.3", lw=0.4, ls=":")
            ax.set_xticks([0.4, 1.2, 2.0])
            ax.set_xticklabels([])
            ax.set_yticks([5, 6, 7])
            if c == 0:
                ax.set_ylabel(f"{lv:.0f} nm\n$z$ (μm)", labelpad=1)
            else:
                ax.set_yticklabels([])
            if j == 0:
                ax.set_title(lab, fontsize=fs.FS["tiny"], color=col, pad=2, linespacing=1.0)
            if diff:
                r = nums["per_lambda"][f"{LAM_ALL[LI[j]]:g}"][key[2:]]["rel_l2_above_exit_window"]
                ax.text(0.5, 0.97, f"{100 * r:.0f}%", transform=ax.transAxes, ha="center", va="top", fontsize=fs.FS["tiny"],
                        color=col, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))
                if j == nl - 1:
                    ax.set_xticklabels(["0.4", "1.2", "2.0"])
                    ax.set_xlabel("$x$ (μm)", labelpad=1)
                im_d = im
                continue
            # native-resolution strip below the exit plane: the solver's own samples, nearest-neighbour, no interpolation
            dx, nat = NAT[key]
            zn = G[dx]["z_nodes"] * 1e-3
            ks = np.flatnonzero((zn >= ZS[0] - 1e-9) & (zn <= ZS[1] + 1e-9))
            sa = fs.axes_mm(fig, x0, y0 - 0.8 - SH, PW, SH)
            blk = nat[DI[j]][ks]
            dz = dx * 1e-3
            im2 = sa.imshow(np.real(blk) / vmax, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                            extent=(0, PERIOD, zn[ks[0]] - dz / 2, zn[ks[-1]] + dz / 2), interpolation="nearest")
            arts.append((im2, blk / vmax))
            for zl in (3.84, 4.44):
                sa.axhline(zl, color="k", lw=0.4)
            sa.set_ylim(ZS[0], ZS[1])
            sa.set_xticks([0.4, 1.2, 2.0])
            sa.set_yticks([3.84, 4.44])
            if c == 0:
                sa.set_yticklabels(["3.84", "4.44"], fontsize=fs.FS["tiny"] - 1)
            else:
                sa.set_yticklabels([])
            sa.text(0.02, 0.06, f"{dx} nm grid samples", transform=sa.transAxes, ha="left", va="bottom",
                    fontsize=fs.FS["tiny"] - 1, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.3))
            if j == nl - 1:
                sa.set_xlabel("$x$ (μm)", labelpad=1)
            else:
                sa.set_xticklabels([])
    xr = 13 + len(COLS) * (PW + GX) + 4 + 0.5
    ylo = ytop - PH - (nl - 1) * RH
    cax = fs.axes_mm(fig, xr, ylo, 1.4, ytop - ylo)
    cb = fig.colorbar(im if a.big else im_d, cax=cax, ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    xb = 13 + ND * (PW + GX) + 4
    if not a.big:
      fig.text(xb / fs.WIDTH_MM, (ytop - (nl - 1) * RH - PH - 12) / H,
             f"colour scale: fields and strips ±1 = max |ref.|;\ndifferences ±1 = {a.dscale:g} × max |ref.|\n"
             "strips: Re $E_x$ on each solver's own grid from the stack\ntop (3.84 μm) via the cladding top (4.44 μm) to the\n"
             "exit plane (4.92 μm), as grid samples (reference column: 10 nm run)",
             ha="left", va="top", fontsize=fs.FS["tiny"] - 0.5, color=fs.MUTED, linespacing=1.15)
    fig.text(0.5, (H - 4) / H, f"held-out stack {a.seed} ({nums['family']}): field above the exit plane, angular-spectrum propagated "
             "from each solver's exit field (10 nm display grid)", ha="center", va="center", fontsize=fs.FS["tiny"], color=fs.MUTED)
    clock = None
    if movie:
        clock = fig.text(0.985, (H - 9) / H, "", ha="right", va="center", fontsize=fs.FS["small"])
    else:
        fs.letter(fig, 1, ytop + 4, "a")
        if not a.big:
            fs.letter(fig, xb - 2, ytop + 4, "b")
        for j, lv in enumerate(lams):
            ax = fs.axes_mm(fig, 14 + j * 86, 8, 76, 18)
            for nm, lab, col, ls in (("ref", "reference", fs.INK, "-"), ("learned60", "learned 60 nm", fs.OURS, "--"),
                                     ("classical60", "classical 60 nm", fs.META, "-")) + ((("yee20", "corrected 20 nm", fs.HOST, ":"),) if not a.three else ()):
                ax.plot(x, np.abs(F[nm][j][kc]) ** 2, ls, color=col, lw=0.9, label=lab)
            ax.set(xlim=(0, PERIOD), xlabel=f"$x$ (μm);  {lv:.0f} nm, {ZC:g} μm above exit plane")
            if j == 0:
                ax.set_ylabel("$|E_x|^2$", labelpad=1)
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=fs.FS["tiny"] - 0.8, ncol=4,
                          handlelength=1.5, columnspacing=0.8, frameon=False, borderaxespad=0.2)
        fs.letter(fig, 1, 30, "b" if a.big else "c")
    return fig, arts, clock


fig, _, _ = build(False)
for ext, kw in (("pdf", dict(dpi=fs.RASTER_DPI)), ("png", dict(dpi=300))):
    fig.savefig(D / f"field_stack_above{SUF}.{ext}", format=ext, **kw)
fs.plt.close(fig)
print("saved", D / "field_stack_above")
if not a.no_movie:
    fig, arts, clock = build(True)
    nfr = a.cycles * a.frames_per_cycle

    def draw(k):
        ph = np.exp(-2j * np.pi * k / a.frames_per_cycle)
        for im, arr in arts:
            im.set_data(np.real(arr * ph))
        clock.set_text(f"$\\omega t$ = {k / a.frames_per_cycle:.2f} × 2π (each row at its own wavelength)")

    draw(a.frames_per_cycle // 4)
    name = f"stack_s{a.seed}_above_harmonic{SUF}"
    fig.savefig(OUT / f"{name}_poster.png", dpi=200)
    w = FFMpegWriter(fps=a.fps, codec="libx264", bitrate=-1,
                     extra_args=["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-crf", "20"])
    t1 = time.time()
    with w.saving(fig, str(OUT / f"{name}.mp4"), 140):
        for k in range(nfr):
            draw(k)
            w.grab_frame()
    inf = dict(movie=f"{name}.mp4", frames=nfr, fps=a.fps, duration_s=nfr / a.fps, seconds_prep=t_prep,
               seconds_render=time.time() - t1, mp4_mb=(OUT / f"{name}.mp4").stat().st_size / 2 ** 20)
    json.dump(inf, open(OUT / f"{name}_info.json", "w"), indent=1)
    print(json.dumps(inf))
