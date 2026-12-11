"""Movie 2: Re[Ex(x, z) exp(-i phi)] through the 16-layer D = 10 um lens over two optical cycles (phi = omega t, the
same phase in every column), 20 nm verification grid above the learned 60 nm grid at 450 / 550 / 650 nm, from the
harmonic fields of lens_fields.py: FDTD below the exit plane, angular spectrum of the aperture-limited exit field
above it (as lens_fig.py; here on the GPU). Fields normalized per wavelength by the axial peak |Ex| of the 20 nm grid.
Output: runs/field_figs/movies/lens_D10L16_harmonic.mp4 and a poster frame PNG.
usage: python lens_movie.py [--fps 24] [--cycles 2] [--frames-per-cycle 48]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
import movie_util as mu  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--cycles", type=int, default=2)
ap.add_argument("--frames-per-cycle", type=int, default=60)
a = ap.parse_args()
t0 = time.time()
D = fs.ROOT / "runs" / "field_figs"
OUT = D / "movies"
OUT.mkdir(parents=True, exist_ok=True)
L = {dx: np.load(D / f"lens_D10L16_dx{dx}.npz") for dx in (60, 20)}
GAP, XW, ZMAX = 0.48, 6.0, 8.0
R, F = float(L[20]["diam_um"]) / 2, float(L[20]["focal_um"])
TOP = float(L[20]["top_nm"]) * 1e-3
lam = [float(v) for v in L[20]["lam_nm"]]
zs = np.arange(GAP, ZMAX + 1e-9, 0.02)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def full_exit(Eq):
    Nq = Eq.shape[-1] - 1
    row = np.concatenate([Eq[:, Nq - 1::-1], Eq[:, :Nq]], 1)
    return np.concatenate([row[Nq:0:-1], row[:Nq]], 0)


def propagate(Eq, h, lam_um):
    """As lens_fig.propagate, in torch (complex Ex on y = 0, |x| <= XW, at heights zs)."""
    Nq = Eq.shape[-1] - 1
    n, pad = 2 * Nq, 4 * Nq
    o, c0 = n // 2, 2 * Nq
    x_, y_ = (np.arange(n) - Nq + 0.5) * h, (np.arange(n) - Nq) * h
    r = np.hypot(*np.meshgrid(x_, y_))
    kx = 2 * np.pi * np.fft.fftfreq(pad, h)
    kk = torch.tensor(np.add.outer(kx ** 2, kx ** 2), device=dev)
    k = 2 * np.pi / lam_um
    kz = torch.sqrt((k ** 2 - kk).clamp_min(0))
    prop = (kk < k ** 2).to(torch.complex128)
    P = np.zeros((pad, pad), complex)
    P[o:o + n, o:o + n] = full_exit(Eq) * (r <= R)
    Fk = torch.fft.fft2(torch.tensor(np.fft.ifftshift(P), device=dev)) * torch.tensor(np.exp(-1j * kx * h / 2)[None, :], device=dev)
    xw = int(round(XW / h))
    out = np.empty((len(zs), 2 * xw + 1), complex)
    for i, z in enumerate(zs):
        u = torch.fft.fftshift(torch.fft.ifft2(Fk * torch.exp(1j * kz * (z - GAP)) * prop))
        out[i] = u[c0, c0 - xw:c0 + xw + 1].cpu().numpy()
    return np.arange(-xw, xw + 1) * h, out


def near(dx):
    d = L[dx]
    Nq = int(d["Nq"])
    h = dx * 1e-3
    xz = d["xz"][:, :, :Nq]
    xs = (np.arange(Nq) + 0.5) * h
    full = np.concatenate([xz[:, :, ::-1], xz], -1)
    z = d["z_nodes"] * 1e-3 - TOP
    m = (z >= -TOP - 0.3) & (z <= GAP + 1e-9)
    return np.concatenate([-xs[::-1], xs]), z[m], full[:, m]


NEAR = {dx: near(dx) for dx in (60, 20)}
PROP = {}
for dx in (60, 20):
    li = [int(np.argmin(np.abs(L[dx]["lam_all"] - v))) for v in lam]
    PROP[dx] = [propagate(L[dx]["exit_quarter"][i], dx * 1e-3, lam[j] * 1e-3) for j, i in enumerate(li)]
NORM = [float(np.abs(PROP[20][j][1][:, len(PROP[20][j][0]) // 2]).max()) for j in range(len(lam))]
t_prep = time.time() - t0

import matplotlib  # noqa: E402
matplotlib.rcParams["animation.ffmpeg_path"] = mu.ffmpeg_path()
from matplotlib.animation import FFMpegWriter  # noqa: E402

fs.apply()
W_MM, H_MM = 183.0, 112.0
fig = fs.figure(H_MM, W_MM)
PW, PH = 50.0, 46.0
X0s = [14, 14 + PW + 5, 14 + 2 * (PW + 5)]
ROWS = [(20, "20 nm verification", fs.HOST), (60, "learned 60 nm", fs.OURS)]
arts = []
for j, lv in enumerate(lam):
    for i, (dx, lab, col) in enumerate(ROWS):
        ax = fs.axes_mm(fig, X0s[j], 58 - i * (PH + 3.0), PW, PH)
        xn, zn, fn = NEAR[dx]
        xp, pp = PROP[dx][j]
        h = dx * 1e-3
        kw = dict(origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        im1 = ax.imshow(np.real(fn[j]) / NORM[j], extent=(xn[0] - h / 2, xn[-1] + h / 2, zn[0] - h / 2, zn[-1] + h / 2), **kw)
        im2 = ax.imshow(np.real(pp) / NORM[j], extent=(xp[0] - h / 2, xp[-1] + h / 2, zs[0], zs[-1]), **kw)
        arts.append((im1, im2, fn[j] / NORM[j], pp / NORM[j]))
        ax.axhline(GAP, color="0.2", lw=0.4, ls="--")
        for zl in (-TOP, -TOP + float(L[dx]["H_nm"]) * 1e-3, 0.0):
            ax.axhline(zl, color="0.2", lw=0.4)
        ax.plot([-R, R], [F, F], ls=":", color="0.1", lw=0.5)
        ax.set(xlim=(-XW, XW), ylim=(-TOP - 0.3, ZMAX))
        ax.set_xticks([-5, 0, 5])
        if i == 0:
            ax.set_title(f"{lv:.0f} nm", fontsize=fs.FS["small"], pad=1.5)
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("$x$ (μm)", labelpad=1)
        if j == 0:
            ax.set_ylabel("$z$ (μm)", labelpad=1)
        else:
            ax.set_yticklabels([])
        ax.text(0.03, 0.97, lab, transform=ax.transAxes, ha="left", va="top", fontsize=fs.FS["tiny"], color=col,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))
        if j == 2:
            ax.text(XW * 0.95, F + 0.15, "$f$", ha="right", va="bottom", fontsize=fs.FS["tiny"])
cax = fs.axes_mm(fig, X0s[2] + PW + 2, 58 - PH - 3.0, 1.6, 2 * PH + 3.0)
cb = fig.colorbar(arts[0][0], cax=cax)
cb.set_label("Re[$E_x\\,e^{-i\\omega t}$] / axial peak of 20 nm", fontsize=fs.FS["tiny"], labelpad=1)
cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
clock = fig.text(14 / W_MM, 107 / H_MM, "", fontsize=fs.FS["small"], ha="left", va="center")
fig.text(0.5, 107 / H_MM, "16-layer lens, D = 10 μm, f = 5.1 μm: FDTD below the dashed exit plane, angular spectrum above",
         fontsize=fs.FS["tiny"], ha="center", va="center", color=fs.MUTED)

nfr = a.cycles * a.frames_per_cycle


def draw(k):
    phi = 2 * np.pi * k / a.frames_per_cycle
    ph = np.exp(-1j * phi)
    for im1, im2, f1, f2 in arts:
        im1.set_data(np.real(f1 * ph))
        im2.set_data(np.real(f2 * ph))
    clock.set_text(f"$\\omega t$ = {k / a.frames_per_cycle:.2f} × 2π")


dpi = 150
draw(a.frames_per_cycle // 4)
fig.savefig(OUT / "lens_D10L16_harmonic_poster.png", dpi=200)
w = FFMpegWriter(fps=a.fps, codec="libx264", bitrate=-1, extra_args=["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-crf", "20"])
t1 = time.time()
with w.saving(fig, str(OUT / "lens_D10L16_harmonic.mp4"), dpi):
    for k in range(nfr):
        draw(k)
        w.grab_frame()
info = dict(frames=nfr, fps=a.fps, duration_s=nfr / a.fps, seconds_prep=t_prep, seconds_render=time.time() - t1,
            mp4_mb=(OUT / "lens_D10L16_harmonic.mp4").stat().st_size / 2 ** 20, device=dev, norm=NORM)
json.dump(info, open(OUT / "lens_movie_info.json", "w"), indent=1)
print(json.dumps(info))
