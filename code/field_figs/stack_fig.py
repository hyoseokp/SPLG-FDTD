"""Draft panels for Fig. 3: time-domain Ex on an x-z cross-section of a held-out SiN stack (stack_fields.py output),
reference vs learned and classical 60 nm, and difference maps on a common colour scale; exit-plane maps (x-y) at
the last instant. Also writes the numbers quoted in the captions (stack_numbers.json).

Common footing of the grids:
  amplitude  each grid divided by its own source scale: least-squares fit of the laterally uniform Ex trace at
             z = -360 nm of an all-silica run to that of the 10 nm grid (cubic interpolation in time), then all by
             the peak of the 10 nm trace (incident pulse peak = 1);
  space      lateral band limit and resampling by FFT (the cell is periodic): the field is evaluated at the Ex
             positions ((i + 1/2) h, j h) of the target grid from its lateral Fourier series truncated to
             |m|, |n| < N_target / 2; z planes: the node planes of the coarser grid (all grids share them);
  reference  Richardson (4 E10 - E20) / 3 of the band-limited 10 and 20 nm fields (as the exit orders of the paper).
Relative L2 differences vs the reference are taken over the band-limited 3D fields on the 60 nm sample points,
z in [-600, 5040] nm (outside the CPML), and over the region above the stack (z >= 3840 nm).
usage: python stack_fig.py [--seed 360]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=360)
ap.add_argument("--dir", default=str(fs.ROOT / "runs" / "field_figs"))
a = ap.parse_args()
D = Path(a.dir)
Z_LO, PERIOD = -1080, 2400
H_STACK, TOP, MON = 3840, 4440, 4920
WIN = (-600, 5040)


def load(dx):
    return np.load(D / f"stack_s{a.seed}_dx{dx}.npz")


G = {dx: load(dx) for dx in (60, 20, 10)}
TIMES = [float(t) for t in G[60]["times"]]


def tkey(t):
    return f"{t:g}"


# ---------------------------------------------------------------- amplitude scale per grid
def trace(dx):
    tr = G[dx]["trace"].astype(np.float64)
    t = (np.arange(len(tr)) + 1) * float(G[dx]["trace_dt_fs"])
    return t, tr


t10, tr10 = trace(10)
cs10 = CubicSpline(t10, tr10)
PEAK = float(np.abs(tr10).max())
SCALE = {}
for dx in (60, 20, 10):
    t, tr = trace(dx)
    m = t <= t10[-1]
    ref = cs10(t[m])
    SCALE[dx] = float((tr[m] * ref).sum() / (ref * ref).sum()) * PEAK


# ---------------------------------------------------------------- band-limited resampling
def resample(E, n_out):
    """E (P, N, N) [z, y, x] Ex samples at x = (i + 1/2) h, y = j h -> (P, n_out, n_out) at the Ex positions of the
    grid with n_out cells per period, lateral Fourier series truncated to |m| < n_out / 2."""
    N = E.shape[-1]
    K = n_out // 2 - 1
    Fc = np.fft.fft2(E) / N ** 2
    m = np.fft.fftfreq(N, 1.0 / N).astype(int)
    Fc = Fc * np.exp(-1j * np.pi * m / N)[None, None, :]                     # x samples offset by half a cell
    keep = np.abs(m) <= K
    mi = m[keep]
    sub = Fc[:, keep][:, :, keep]
    out = np.zeros((E.shape[0], n_out, n_out), complex)
    idx = mi % n_out
    out[:, idx[:, None], idx[None, :]] = sub * np.exp(1j * np.pi * mi / n_out)[None, None, :]
    return np.real(np.fft.ifft2(out) * n_out ** 2)


def z_planes(dx, step_nm):
    z = G[dx]["z_nodes"]
    k = np.flatnonzero(((z - Z_LO) % step_nm == 0))
    return k, z[k]


def field(dx, name, t):
    return G[dx][f"snap_{name}_{tkey(t)}"].astype(np.float64) / SCALE[dx]


nums = dict(seed=a.seed, family=str(G[60]["family"]), times_fs=TIMES, amplitude_scale_rel_10nm={str(k): v / SCALE[10] for k, v in SCALE.items()},
            window_nm=WIN, region_above_stack_nm=[H_STACK, WIN[1]], per_time={})
for dx in (60, 20, 10):
    nums[f"run_info_{dx}nm"] = json.loads(str(G[dx]["info"]))

k60, z60 = z_planes(60, 60)
k20_60, _ = z_planes(20, 60)
k10_60, _ = z_planes(10, 60)
k20_20, z20 = z_planes(20, 20)
k10_20, _ = z_planes(10, 20)
win60 = (z60 >= WIN[0]) & (z60 <= WIN[1])
above60 = (z60 >= H_STACK) & (z60 <= WIN[1])
J60, J20 = 20, 60                                                           # y = 1200 nm row on the 40 / 120 grids
PANELS = {}
for t in TIMES:
    e10, e20 = field(10, "yee10", t), field(20, "yee20", t)
    lrn, cls = field(60, "learned60", t), field(60, "classical60", t)
    R60 = (4 * resample(e10[k10_60], 40) - resample(e20[k20_60], 40)) / 3
    S60 = dict(learned60=resample(lrn[k60], 40), classical60=resample(cls[k60], 40), yee20=resample(e20[k20_60], 40),
               yee10=resample(e10[k10_60], 40))
    R20 = (4 * resample(e10[k10_20], 120) - resample(e20[k20_20], 120)) / 3                 # display: 20 nm resolution
    rec = {}
    for nm, S in S60.items():
        d = S - R60
        rel = lambda msk: float(np.sqrt((d[msk] ** 2).sum() / (R60[msk] ** 2).sum()))
        sl = (d[win60, J60] ** 2).sum() / (R60[win60, J60] ** 2).sum()
        cz = lambda X: float((X[win60] ** 2).sum((1, 2)) @ z60[win60] / (X[win60] ** 2).sum())
        rec[nm] = dict(rel_l2_window=rel(win60), rel_l2_above_stack=rel(above60), rel_l2_slice=float(np.sqrt(sl)),
                       energy_centroid_shift_nm=cz(S) - cz(R60), energy_ratio=float((S[win60] ** 2).sum() / (R60[win60] ** 2).sum()))
    rec["reference_peak_abs"] = float(np.abs(R60[win60]).max())
    nums["per_time"][tkey(t)] = rec
    PANELS[t] = dict(R20=R20[:, J20], R60=R60[:, J60], **{k: v[:, J60] for k, v in S60.items()},
                     exitR=R60[np.flatnonzero(z60 == MON)[0]], **{f"exit_{k}": v[np.flatnonzero(z60 == MON)[0]] for k, v in S60.items()})
json.dump(nums, open(D / "stack_numbers.json", "w"), indent=1)
np.savez_compressed(D / f"stack_s{a.seed}_panels.npz", z60=z60, z20=z20, times=np.array(TIMES),
                    **{f"{k}_{tkey(t)}": v for t, P in PANELS.items() for k, v in P.items()})
print(json.dumps({k: {s: round(100 * v["rel_l2_window"], 2) for s, v in r.items() if isinstance(v, dict)}
                  for k, r in nums["per_time"].items()}))

# ---------------------------------------------------------------- figure: x-z sections
fs.apply()
CMAP = "RdBu_r"
x60 = (np.arange(40) + 0.5) * 0.06
x20 = (np.arange(120) + 0.5) * 0.02
ZR = (WIN[0] * 1e-3, WIN[1] * 1e-3)
fig = fs.figure(156)
ROWS = [("R20", "reference", None), ("learned60", "learned 60 nm", fs.OURS), ("classical60", "classical 60 nm", fs.META),
        ("d_learned60", "learned $-$ ref.", fs.OURS), ("d_classical60", "classical $-$ ref.", fs.META),
        ("d_yee20", "corrected 20 nm $-$ ref.", fs.HOST)]
X0, PW, PH, GAPX = 15.0, 49.0, 18.6, 4.5
Y_TOP, GAPY = 128.0, 3.2
ims = {}
for j, t in enumerate(TIMES):
    P = PANELS[t]
    vmax = float(np.quantile(np.abs(P["R60"][(z60 >= WIN[0]) & (z60 <= WIN[1])]), 0.995))
    for i, (key, lab, col) in enumerate(ROWS):
        y = Y_TOP - i * (PH + GAPY) - (2.5 if i >= 3 else 0)
        ax = fs.axes_mm(fig, X0 + j * (PW + GAPX), y, PW, PH)
        if key == "R20":
            img, zz, xx = P["R20"], z20 * 1e-3, x20
        elif key.startswith("d_"):
            img, zz, xx = P[key[2:]] - P["R60"], z60 * 1e-3, x60
        else:
            img, zz, xx = P[key], z60 * 1e-3, x60
        dz, dxx = zz[1] - zz[0], xx[1] - xx[0]
        im = ax.imshow(img.T / vmax, origin="lower", aspect="auto", cmap=CMAP, vmin=-1, vmax=1, interpolation="nearest",
                       extent=(zz[0] - dz / 2, zz[-1] + dz / 2, xx[0] - dxx / 2, xx[-1] + dxx / 2))
        ims[i] = im
        for zl, ls in ((0, "-"), (H_STACK, "-"), (TOP, ":"), (MON, "--")):
            ax.axvline(zl * 1e-3, color="0.25", lw=0.4, ls=ls)
        ax.set_xlim(*ZR)
        ax.set_ylim(0, 2.4)
        ax.set_yticks([0, 1.2, 2.4])
        if i == len(ROWS) - 1:
            ax.set_xlabel("$z$ (μm)", labelpad=1)
        else:
            ax.set_xticklabels([])
        if j == 0:
            ax.set_ylabel("$x$ (μm)", labelpad=1)
        else:
            ax.set_yticklabels([])
        if key.startswith("d_"):
            r = nums["per_time"][tkey(t)][key[2:]]["rel_l2_window"]
            ax.text(0.985, 0.93, f"{100 * r:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=fs.FS["tiny"],
                    color=col, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6))
        if j == 0:
            ax.text(0.015, 0.93, lab, transform=ax.transAxes, ha="left", va="top", fontsize=fs.FS["tiny"],
                    color=col or fs.INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6))
        if i == 0:
            ax.set_title(f"$t$ = {t:.0f} fs", fontsize=fs.FS["small"], pad=2)
cax = fs.axes_mm(fig, X0 + 3 * PW + 2 * GAPX + 2.0, Y_TOP - 2 * (PH + GAPY), 1.6, 3 * PH + 2 * GAPY)
cb = fig.colorbar(ims[0], cax=cax)
cb.set_label("$E_x$ / peak of reference", fontsize=fs.FS["tiny"], labelpad=1)
cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
cax = fs.axes_mm(fig, X0 + 3 * PW + 2 * GAPX + 2.0, Y_TOP - 5 * (PH + GAPY) - 2.5, 1.6, 3 * PH + 2 * GAPY)
cb = fig.colorbar(ims[3], cax=cax)
cb.set_label("difference, same scale", fontsize=fs.FS["tiny"], labelpad=1)
cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
fs.letter(fig, 1, Y_TOP + PH + 5.5, "a")
fs.letter(fig, 1, Y_TOP - 3 * (PH + GAPY) + PH + 0.5, "b")


def save(fig, name):
    for ext, kw in (("pdf", dict(dpi=fs.RASTER_DPI)), ("png", dict(dpi=300))):
        fig.savefig(D / f"{name}.{ext}", format=ext, **kw)
    fs.plt.close(fig)
    print("saved", D / name)


save(fig, "field_stack_xz")

# ---------------------------------------------------------------- figure: exit-plane maps at the last instant
t = TIMES[-1]
P = PANELS[t]
fig = fs.figure(52)
vmax = float(np.abs(P["exitR"]).max())
COLS = [("exitR", "reference"), ("exit_learned60", "learned 60 nm"), ("exit_classical60", "classical 60 nm"),
        ("d_exit_learned60", "learned $-$ ref."), ("d_exit_classical60", "classical $-$ ref.")]
for j, (key, lab) in enumerate(COLS):
    ax = fs.axes_mm(fig, 12 + j * 32.5, 9, 29, 29)
    img = P[key[2:]] - P["exitR"] if key.startswith("d_") else P[key]
    im = ax.imshow(img / vmax, origin="lower", cmap=CMAP, vmin=-1, vmax=1, extent=(0, 2.4, 0, 2.4), interpolation="nearest")
    ax.set_title(lab, fontsize=fs.FS["small"], pad=2)
    ax.set_xlabel("$x$ (μm)", labelpad=1)
    ax.set_xticks([0.4, 1.2, 2.0])
    ax.set_yticks([0.4, 1.2, 2.0])
    if j == 0:
        ax.set_ylabel("$y$ (μm)", labelpad=1)
    else:
        ax.set_yticklabels([])
    if key.startswith("d_"):
        dd = img
        r = float(np.sqrt((dd ** 2).sum() / (P["exitR"] ** 2).sum()))
        nums["per_time"][tkey(t)][key[7:]]["rel_l2_exit_plane"] = r
        ax.text(0.97, 0.95, f"{100 * r:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=fs.FS["tiny"],
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6))
cax = fs.axes_mm(fig, 12 + 5 * 32.5 - 1.5, 9, 1.6, 29)
cb = fig.colorbar(im, cax=cax)
cb.set_label("$E_x$ / peak of ref.", fontsize=fs.FS["tiny"], labelpad=1)
cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
fs.letter(fig, 1, 44, "c", title=f"exit plane ($z$ = 4.92 μm), $t$ = {t:.0f} fs")
save(fig, "field_stack_exit")
json.dump(nums, open(D / "stack_numbers.json", "w"), indent=1)
