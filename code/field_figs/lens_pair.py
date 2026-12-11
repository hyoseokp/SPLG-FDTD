"""Matched lens pair (Fig. 6 draft panel and Movie 2b): the 16-layer D = 10 um, f = 5.1 um, H = 3.84 um lens designed
on the CLASSICAL 60 nm model (runs_pod/reverify_classical2/d10L16, the pair with the largest classical over-prediction
of the focal figure of merit in lens_table.json) and the one designed on the LEARNED 60 nm model
(runs_pod/highna_learned/ld10L16, same case, seed and schedule). For each: the design model's own 60 nm field next to
the 20 nm verification grid of the same binary design (lens_fields.py --design ... --name H384_<arm>).
Re Ex on y = 0: FDTD below the exit plane, angular spectrum of the aperture-limited exit field above it (lens_fig.py);
every panel of a wavelength normalized by the axial peak |Ex| of the learned design's 20 nm verification.
Outputs: runs/field_figs/field_lens_pair.{png,pdf}, lens_pair_numbers.json, movies/lens_pair_harmonic.mp4 (+ poster).
usage: python lens_pair.py [--no-movie]"""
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
ap.add_argument("--no-movie", action="store_true")
ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--cycles", type=int, default=3)
ap.add_argument("--frames-per-cycle", type=int, default=48)
a = ap.parse_args()
t0 = time.time()
D = fs.ROOT / "runs" / "field_figs"
OUT = D / "movies"
OUT.mkdir(parents=True, exist_ok=True)
ARMS = ("classical", "learned")
L = {(arm, dx): np.load(D / f"lens_H384_{arm}_dx{dx}.npz") for arm in ARMS for dx in (60, 20)}
ref = L[("learned", 20)]
GAP, XW, ZMAX, DISP, DSC = 0.48, 6.0, 16.0, 0.01, 0.3            # display grid 10 nm above the exit plane
R, F = float(ref["diam_um"]) / 2, float(ref["focal_um"])
TOP = float(ref["top_nm"]) * 1e-3
HS = float(ref["H_nm"]) * 1e-3
lam = [float(v) for v in ref["lam_nm"]]
zs = np.arange(GAP, ZMAX + 1e-9, DISP)
XD = np.arange(-XW, XW + 1e-9, DISP)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def full_exit(Eq):
    Nq = Eq.shape[-1] - 1
    row = np.concatenate([Eq[:, Nq - 1::-1], Eq[:, :Nq]], 1)
    return np.concatenate([row[Nq:0:-1], row[:Nq]], 0)


def propagate(Eq, h, lam_um):
    """Complex Ex on y = 0, |x| <= XW (display grid XD), heights zs above the top, from the aperture-limited exit
    field (focus_maps conventions): the exact angular spectrum of the propagating waves, summed directly onto the
    display points (the propagated field is band-limited to |k| < k0, so any display spacing is exact)."""
    Nq = Eq.shape[-1] - 1
    n, pad = 2 * Nq, 4 * Nq
    o = n // 2
    x_, y_ = (np.arange(n) - Nq + 0.5) * h, (np.arange(n) - Nq) * h
    r = np.hypot(*np.meshgrid(x_, y_))
    kx = 2 * np.pi * np.fft.fftfreq(pad, h)
    k = 2 * np.pi / lam_um
    P = np.zeros((pad, pad), complex)
    P[o:o + n, o:o + n] = full_exit(Eq) * (r <= R)
    Fk = torch.fft.fft2(torch.tensor(np.fft.ifftshift(P), device=dev)) * torch.tensor(np.exp(-1j * kx * h / 2)[None, :], device=dev)
    idx = np.flatnonzero(np.abs(kx) < k)
    it = torch.tensor(idx, device=dev)
    A = Fk.index_select(0, it).index_select(1, it) / pad ** 2                       # (ky, kx), propagating band
    kk = np.add.outer(kx[idx] ** 2, kx[idx] ** 2)
    KZ = torch.tensor(np.sqrt(np.clip(k ** 2 - kk, 0, None)), device=dev)
    A = A * torch.tensor(kk < k ** 2, device=dev)
    EX = torch.exp(1j * torch.tensor(np.outer(kx[idx], XD), device=dev))           # (kx, x)
    out = []
    zt = torch.tensor(zs - GAP, device=dev)
    for c in range(0, len(zs), 64):
        ph = torch.exp(1j * zt[c:c + 64, None, None] * KZ[None])                   # (z, ky, kx)
        out.append(((ph * A[None]).sum(1) @ EX).cpu().numpy())
    return XD, np.concatenate(out, 0)


def near(d, dx):
    Nq = int(d["Nq"])
    h = dx * 1e-3
    xz = d["xz"][:, :, :Nq]
    xs = (np.arange(Nq) + 0.5) * h
    full = np.concatenate([xz[:, :, ::-1], xz], -1)
    z = d["z_nodes"] * 1e-3 - TOP
    m = (z >= -TOP - 0.3) & (z <= GAP + 1e-9)
    return np.concatenate([-xs[::-1], xs]), z[m], full[:, m]


NEAR, PROP = {}, {}
for key, d in L.items():
    dx = key[1]
    NEAR[key] = near(d, dx)
    li = [int(np.argmin(np.abs(d["lam_all"] - v))) for v in lam]
    PROP[key] = [propagate(d["exit_quarter"][i], dx * 1e-3, lam[j] * 1e-3) for j, i in enumerate(li)]
axial = lambda key, j: np.abs(PROP[key][j][1][:, len(PROP[key][j][0]) // 2]) ** 2
NORM = [float(np.sqrt(axial(("learned", 20), j).max())) for j in range(len(lam))]

nums = dict(pair=dict(classical=str(L[("classical", 20)]["design"]), learned=str(L[("learned", 20)]["design"])),
            case="D10, H 3.84, 16 layers, seed 0", lam_nm=lam, normalization="axial peak |Ex| of the learned design, 20 nm grid",
            run_info={f"{arm}_{dx}": json.loads(str(L[(arm, dx)]["info"])) for arm in ARMS for dx in (60, 20)}, arms={})
for arm in ARMS:
    fm, fv = L[(arm, 60)]["fom"], L[(arm, 20)]["fom"]
    rec = dict(fom_model_mean=float(fm.mean()), fom_20nm_mean=float(fv.mean()), overprediction_mean=float((fm - fv).mean()),
               overprediction_max=float((fm - fv).max()),
               overprediction_max_at_nm=float(L[(arm, 20)]["lam_all"][int(np.argmax(fm - fv))]), per_lambda={})
    for j, lv in enumerate(lam):
        am, av = axial((arm, 60), j), axial((arm, 20), j)
        pm, pv = PROP[(arm, 60)][j][1], PROP[(arm, 20)][j][1]
        li = int(np.argmin(np.abs(L[(arm, 20)]["lam_all"] - lv)))
        rec["per_lambda"][f"{lv:g}"] = dict(
            fom_model=float(fm[li]), fom_20nm=float(fv[li]),
            z_focus_model_um=float(zs[am.argmax()]), z_focus_20nm_um=float(zs[av.argmax()]),
            axial_peak_model_rel=float(am.max() / NORM[j] ** 2), axial_peak_20nm_rel=float(av.max() / NORM[j] ** 2),
            focus_shift_model_minus_20nm_um=float(zs[am.argmax()] - zs[av.argmax()]),
            peak_ratio_model_over_20nm=float(am.max() / av.max()),
            rel_l2_model_vs_20nm_above_exit=float(np.linalg.norm(pm - pv) / np.linalg.norm(pv)))
    nums["arms"][arm] = rec
json.dump(nums, open(D / "lens_pair_numbers.json", "w"), indent=1)
print(json.dumps({arm: {k: v for k, v in r.items() if k != "per_lambda"} | {"per_lambda": r["per_lambda"]} for arm, r in nums["arms"].items()}, indent=0))
t_prep = time.time() - t0

# ---------------------------------------------------------------- figure (and movie frames)
import matplotlib  # noqa: E402
matplotlib.rcParams["animation.ffmpeg_path"] = mu.ffmpeg_path()
from matplotlib.animation import FFMpegWriter  # noqa: E402

fs.apply()
COLS = [(("classical", 60), "classical model\n(60 nm, its own design)", fs.META),
        (("classical", 20), "same design,\n20 nm verification", fs.HOST),
        (("learned", 60), "learned model\n(60 nm, its own design)", fs.OURS),
        (("learned", 20), "same design,\n20 nm verification", fs.HOST)]


def build(movie):
    HF = 182
    fig = fs.figure(HF)
    PW, PH, G1, G2 = 24.0, 40.0, 1.8, 5.0
    xs = [12, 12 + PW + G1, 12 + 2 * PW + G1 + G2, 12 + 3 * PW + 2 * G1 + G2]
    xs += [xs[3] + PW + G2 + 1, xs[3] + 2 * PW + G1 + G2 + 1]
    arts = []
    ytop = HF - 16 - PH
    for j, lv in enumerate(lam):
        y0 = ytop - j * (PH + 4)
        for c in range(6):
            ax = fs.axes_mm(fig, xs[c], y0, PW, PH)
            kw = dict(origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
            ext_p = (XD[0] - DISP / 2, XD[-1] + DISP / 2, zs[0] - DISP / 2, zs[-1] + DISP / 2)
            if c < 4:
                key, lab, col = COLS[c]
                xn, zn, fn = NEAR[key]
                pp = PROP[key][j][1]
                h = key[1] * 1e-3
                im1 = ax.imshow(np.real(fn[j]) / NORM[j], extent=(xn[0] - h / 2, xn[-1] + h / 2, zn[0] - h / 2, zn[-1] + h / 2), **kw)
                im2 = ax.imshow(np.real(pp) / NORM[j], extent=ext_p, **kw)
                arts.append((im1, fn[j] / NORM[j]))
                arts.append((im2, pp / NORM[j]))
                for zl in (-TOP, -TOP + HS, 0.0):
                    ax.axhline(zl, color="0.2", lw=0.4)
                if j == len(lam) - 1:
                    ax.text(0.03, 0.015, f"{key[1]} nm grid\nsamples", transform=ax.transAxes, ha="left", va="bottom",
                            fontsize=fs.FS["tiny"] - 1.5, linespacing=1.0,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.3))
                r = nums["arms"][key[0]]["per_lambda"][f"{lv:g}"]
                pk = r["axial_peak_model_rel"] if key[1] == 60 else r["axial_peak_20nm_rel"]
                ax.text(0.97, 0.985, f"peak {pk:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=fs.FS["tiny"] - 1,
                        color=col, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.4))
            else:
                arm = ARMS[c - 4]
                col = fs.META if arm == "classical" else fs.OURS
                lab = f"{arm} model $-$\nits 20 nm verification"
                dd = (PROP[(arm, 60)][j][1] - PROP[(arm, 20)][j][1]) / (DSC * NORM[j])
                im2 = ax.imshow(np.real(dd), extent=ext_p, **kw)
                arts.append((im2, dd))
                ax.axhline(0.0, color="0.2", lw=0.4)
                r = nums["arms"][arm]["per_lambda"][f"{lv:g}"]
                ax.text(0.97, 0.985, f"{100 * r['rel_l2_model_vs_20nm_above_exit']:.0f}%", transform=ax.transAxes, ha="right",
                        va="top", fontsize=fs.FS["tiny"] - 1, color=col,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.4))
            ax.axhline(GAP, color="0.2", lw=0.4, ls="--")
            ax.plot([-R, R], [F, F], ls=":", color="0.1", lw=0.5)
            ax.set(xlim=(-XW, XW), ylim=(-TOP - 0.3, ZMAX))
            ax.set_xticks([-5, 0, 5])
            ax.set_yticks([-4, 0, 4, 8, 12, 16])
            if j == 0:
                ax.set_title(lab, fontsize=fs.FS["tiny"] - 0.5, color=col, pad=2, linespacing=1.05)
            if j == len(lam) - 1:
                ax.set_xlabel("$x$ (μm)", labelpad=1)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(f"{lv:.0f} nm\n$z$ (μm)", labelpad=1)
            else:
                ax.set_yticklabels([])
    yt_ = (ytop + PH + 10) / HF
    fig.text((xs[0] + PW + G1 / 2) / 183, yt_, "designed on the classical 60 nm model", ha="center", va="center",
             fontsize=fs.FS["tiny"], color=fs.META)
    fig.text((xs[2] + PW + G1 / 2) / 183, yt_, "designed on the learned 60 nm model", ha="center", va="center",
             fontsize=fs.FS["tiny"], color=fs.OURS)
    fig.text((xs[4] + PW + G1 / 2) / 183, yt_, f"differences above the exit plane, ±1 = {DSC:g} × peak", ha="center",
             va="center", fontsize=fs.FS["tiny"], color=fs.MUTED)
    fig.text(0.5, (HF - 3.5) / HF, "below the dashed line: FDTD samples on each grid; above it: angular-spectrum propagation of "
             "each solver's exit field onto a 10 nm display grid", ha="center", va="center", fontsize=fs.FS["tiny"] - 0.5,
             color=fs.MUTED)
    cax = fs.axes_mm(fig, xs[5] + PW + 1.2, ytop - 2 * (PH + 4), 1.4, 3 * PH + 8)
    cb = fig.colorbar(arts[0][0], cax=cax, ticks=[-1, 0, 1])
    cb.set_label("Re $E_x$ / axial peak of the learned design at 20 nm (differences: ±1 = 0.3)", fontsize=fs.FS["tiny"] - 0.5, labelpad=1)
    cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    fs.letter(fig, 1, ytop + PH + 8, "a")
    if not movie:
        for j, lv in enumerate(lam):
            ax = fs.axes_mm(fig, 13 + j * 58, 8.5, 50, 14.5)
            for key, lab, col, ls in ((("classical", 60), "classical model", fs.META, "--"), (("classical", 20), "classical design @ 20 nm", fs.META, "-"),
                                      (("learned", 60), "learned model", fs.OURS, "--"), (("learned", 20), "learned design @ 20 nm", fs.OURS, "-")):
                ax.plot(zs, axial(key, j) / NORM[j] ** 2, color=col, ls=ls, lw=0.9, label=lab)
            ax.axvline(F, color="0.3", lw=0.4, ls=":")
            ax.set(xlim=(GAP, ZMAX), ylim=(0, 1.25))
            ax.set_xlabel(f"$z$ on axis (μm), {lv:.0f} nm", labelpad=1)
            if j == 0:
                ax.set_ylabel("$|E_x|^2$", labelpad=1)
            else:
                ax.set_yticklabels([])
            if j == 2:
                ax.legend(loc="upper right", fontsize=fs.FS["tiny"] - 0.8, handlelength=1.6, ncol=1, labelspacing=0.15)
        fs.letter(fig, 1, 27, "b")
    clock = fig.text(0.985, (HF - 9) / HF, "", ha="right", va="center", fontsize=fs.FS["tiny"]) if movie else None
    return fig, arts, clock


fig, arts, _ = build(False)
for ext, kw in (("pdf", dict(dpi=fs.RASTER_DPI)), ("png", dict(dpi=300))):
    fig.savefig(D / f"field_lens_pair.{ext}", format=ext, **kw)
fs.plt.close(fig)
print("saved", D / "field_lens_pair")
if not a.no_movie:
    fig, arts, clock = build(True)
    nfr = a.cycles * a.frames_per_cycle

    def draw(k):
        ph = np.exp(-2j * np.pi * k / a.frames_per_cycle)
        for im, arr in arts:
            im.set_data(np.real(arr * ph))
        clock.set_text(f"$\\omega t$ = {k / a.frames_per_cycle:.2f} × 2π")

    draw(a.frames_per_cycle // 4)
    fig.savefig(OUT / "lens_pair_harmonic_poster.png", dpi=200)
    w = FFMpegWriter(fps=a.fps, codec="libx264", bitrate=-1,
                     extra_args=["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-crf", "20"])
    t1 = time.time()
    with w.saving(fig, str(OUT / "lens_pair_harmonic.mp4"), 130):
        for k in range(nfr):
            draw(k)
            w.grab_frame()
    inf = dict(frames=nfr, fps=a.fps, duration_s=nfr / a.fps, seconds_prep=t_prep, seconds_render=time.time() - t1,
               mp4_mb=(OUT / "lens_pair_harmonic.mp4").stat().st_size / 2 ** 20)
    json.dump(inf, open(OUT / "lens_pair_movie_info.json", "w"), indent=1)
    print(json.dumps(inf))
