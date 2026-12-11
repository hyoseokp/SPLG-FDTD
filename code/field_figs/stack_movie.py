"""Movie 1: Ex on the x-z slice (y = 1.2 um) of a held-out SiN stack, reference (Richardson 10 / 20 nm) | learned 60 nm |
classical 60 nm | corrected 20 nm side by side on one colour scale and one clock, differences vs the reference below.
--mode pulse:    the broadband pulse of the data set, frames every 0.5 fs from injection until it leaves the top
                 (stack_fields.py --frames-fs 0.5; fine grids interpolated in time onto the same instants);
--mode harmonic: Re[Ex(lambda) exp(-i omega t)] over --cycles optical cycles from the per-wavelength DFT fields
                 (stack_fields.py --dft-lams), all panels at the same phase.
Common footing as stack_common.py. Output: runs/field_figs/movies/stack_s<seed>_<mode>[_<lam>].mp4 + poster PNG.
usage: python stack_movie.py --seed 240 --mode pulse
       python stack_movie.py --seed 240 --mode harmonic --lam 420"""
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
from stack_common import Stack, WIN, H_STACK, TOP, MON  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=240)
ap.add_argument("--mode", default="pulse", choices=("pulse", "harmonic"))
ap.add_argument("--lam", type=float, default=420.0)
ap.add_argument("--fps", type=int, default=20)
ap.add_argument("--cycles", type=int, default=3)
ap.add_argument("--frames-per-cycle", type=int, default=40)
ap.add_argument("--tag", default="")
a = ap.parse_args()
t0 = time.time()
D = fs.ROOT / "runs" / "field_figs"
OUT = D / "movies"
OUT.mkdir(parents=True, exist_ok=True)
S = Stack(D, a.seed, a.tag)
G = S.G
k60, z60 = S.planes(60, 60)
_, z20 = S.planes(20, 20)
win60 = (z60 >= WIN[0]) & (z60 <= WIN[1])
NAMES = ("learned60", "classical60", "yee20")

if a.mode == "pulse":
    times = G[60]["frame_times_fs"]
    get = lambda dx, nm: G[dx][f"frames_{nm}"].astype(np.float64) / S.scale[dx]
    C60 = S.set(get, 40, 60)                                                 # (frames, P, 40)
    C20 = S.set(get, 120, 20)
    vmax = float(np.quantile(np.abs(C60["ref"][:, win60]), 0.999))
    frames = list(range(len(times)))
    stamp = lambda k: f"$t$ = {times[k]:5.1f} fs"
    field = lambda C, nm, k: C[nm][k]
    name = f"stack_s{a.seed}_pulse"
else:
    li = int(np.argmin(np.abs(G[60]["dft_lam_nm"] - a.lam)))
    lv = float(G[60]["dft_lam_nm"][li])
    get = lambda dx, nm: G[dx][f"dftxz_{nm}"][li]
    C60 = S.set(get, 40, 60, real=False)
    C20 = S.set(get, 120, 20, real=False)
    vmax = float(np.quantile(np.abs(C60["ref"][win60]), 0.995))
    frames = list(range(a.cycles * a.frames_per_cycle))
    ph = lambda k: np.exp(-2j * np.pi * k / a.frames_per_cycle)
    stamp = lambda k: f"$\\lambda$ = {lv:.0f} nm\n$\\omega t$ = {k / a.frames_per_cycle:.2f} × 2π"
    field = lambda C, nm, k: np.real(C[nm] * ph(k))
    name = f"stack_s{a.seed}_harmonic_{lv:.0f}nm"
rel = {}
for nm in NAMES:                                                              # window rel. L2 per frame (or total, harmonic)
    if a.mode == "pulse":
        d = ((C60[nm] - C60["ref"])[:, win60] ** 2).sum((1, 2))
        rel[nm] = np.sqrt(d / np.maximum((C60["ref"][:, win60] ** 2).sum((1, 2)), 1e-30))
    else:
        rel[nm] = float(np.sqrt((np.abs(C60[nm] - C60["ref"])[win60] ** 2).sum() / (np.abs(C60["ref"][win60]) ** 2).sum()))
t_prep = time.time() - t0

import matplotlib  # noqa: E402
matplotlib.rcParams["animation.ffmpeg_path"] = mu.ffmpeg_path()
from matplotlib.animation import FFMpegWriter  # noqa: E402

fs.apply()
W_MM, H_MM = 150.0, 160.0
fig = fs.figure(H_MM, W_MM)
PW, PH, GX = 28.0, 62.0, 4.0
X0 = 13.0
x40, x120 = (np.arange(40) + 0.5) * 0.06, (np.arange(120) + 0.5) * 0.02
TOPROW = [("ref", "reference (10/20 nm)", fs.INK), ("learned60", "learned 60 nm", fs.OURS),
          ("classical60", "classical 60 nm", fs.META), ("yee20", "corrected 20 nm", fs.HOST)]
BOT = [(1, "learned60", fs.OURS), (2, "classical60", fs.META), (3, "yee20", fs.HOST)]
ims, labs = {}, {}


def panel(c, r, img, zz, xx, title, col):
    ax = fs.axes_mm(fig, X0 + c * (PW + GX), 88 - r * (PH + 10), PW, PH)
    zz = zz * 1e-3
    dz, dx_ = zz[1] - zz[0], xx[1] - xx[0]
    im = ax.imshow(img / vmax, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest",
                   extent=(xx[0] - dx_ / 2, xx[-1] + dx_ / 2, zz[0] - dz / 2, zz[-1] + dz / 2))
    for zl, ls in ((0, "-"), (H_STACK, "-"), (TOP, ":"), (MON, "--")):
        ax.axhline(zl * 1e-3, color="0.25", lw=0.5, ls=ls)
    ax.set(xlim=(0, 2.4), ylim=(WIN[0] * 1e-3, WIN[1] * 1e-3))
    ax.set_xticks([0.4, 1.2, 2.0])
    ax.set_title(title, fontsize=fs.FS["small"], color=col, pad=2)
    if r == 1:
        ax.set_xlabel("$x$ (μm)", labelpad=1)
    else:
        ax.set_xticklabels([])
    if c == 0 or (r == 1 and c == 1):
        ax.set_ylabel("$z$ (μm)", labelpad=1)
    else:
        ax.set_yticklabels([])
    return ax, im


for c, (nm, title, col) in enumerate(TOPROW):
    k = frames[0]
    img, zz, xx = (field(C20, "ref", k), z20, x120) if nm == "ref" else (field(C60, nm, k), z60, x40)
    _, ims[nm] = panel(c, 0, img, zz, xx, title, col)
for c, nm, col in BOT:
    ax, ims["d_" + nm] = panel(c, 1, field(C60, nm, frames[0]) - field(C60, "ref", frames[0]), z60, x40, "", col)
    ax.set_title(f"{dict((n, t) for n, t, _ in TOPROW)[nm]} $-$ ref.", fontsize=fs.FS["small"], color=col, pad=2)
    labs[nm] = ax.text(0.5, 0.985, "", transform=ax.transAxes, ha="center", va="top", fontsize=fs.FS["tiny"], color=col,
                       bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5))
cax = fs.axes_mm(fig, X0 + 4 * (PW + GX) - 1.0, 88 - (PH + 10), 1.6, 2 * PH + 10)
cb = fig.colorbar(ims["ref"], cax=cax)
cb.set_label("$E_x$ / reference peak (all panels, differences too)", fontsize=fs.FS["tiny"], labelpad=1)
cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
info = fig.text((X0 + 1) / W_MM, (88 - 10 - PH / 2 + 18) / H_MM, "", fontsize=fs.FS["label"] + 1, ha="left", va="center")
fig.text((X0 + 1) / W_MM, (88 - 10 - PH / 2 - 6) / H_MM,
         f"held-out stack {a.seed}\n({S.family})\n\nsolid: stack\nbottom / top\ndotted: cladding\n"
         f"dashed: exit plane\n\n%: rel. L2 diff.\nvs reference\n($z$ < 5.04 μm)",
         fontsize=fs.FS["tiny"], ha="left", va="center", color=fs.MUTED, linespacing=1.25)


def draw(k):
    ims["ref"].set_data(field(C20, "ref", k) / vmax)
    r = field(C60, "ref", k)
    for nm in NAMES:
        f = field(C60, nm, k)
        ims[nm].set_data(f / vmax)
        ims["d_" + nm].set_data((f - r) / vmax)
        v = rel[nm][k] if a.mode == "pulse" else rel[nm]
        labs[nm].set_text(f"{100 * v:.0f}%")
    info.set_text(stamp(k))


poster = int(np.argmin(np.abs(times - 40.0))) if a.mode == "pulse" else frames[a.frames_per_cycle // 4]
draw(poster)
fig.savefig(OUT / f"{name}_poster.png", dpi=200)
dpi = 140
w = FFMpegWriter(fps=a.fps, codec="libx264", bitrate=-1,
                 extra_args=["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-crf", "20"])
t1 = time.time()
with w.saving(fig, str(OUT / f"{name}.mp4"), dpi):
    for k in frames:
        draw(k)
        w.grab_frame()
inf = dict(movie=f"{name}.mp4", frames=len(frames), fps=a.fps, duration_s=len(frames) / a.fps, seconds_prep=t_prep,
           seconds_render=time.time() - t1, mp4_mb=(OUT / f"{name}.mp4").stat().st_size / 2 ** 20, vmax=vmax,
           rel_l2=({k: [float(x) for x in v] for k, v in rel.items()} if a.mode == "pulse" else rel),
           frame_times_fs=[float(x) for x in times] if a.mode == "pulse" else None)
json.dump(inf, open(OUT / f"{name}_info.json", "w"), indent=1)
print(json.dumps({k: v for k, v in inf.items() if k not in ("rel_l2", "frame_times_fs")}))
