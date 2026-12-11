"""Pulse race movie and numbers from race_run.py output (transfer functions H(z, f) per grid, normalized to the
incident field at z0 = -360 nm). A Gaussian pulse (intensity FWHM --tau fs, centre --lam nm) is synthesized exactly from
the per-frequency transfer functions on each grid's own node planes: E(z, t) = sum_f G(f) H(z, f) exp(-i 2 pi f t) /
sum_f G(f) (complex analytic signal; carrier = Re, envelope = |.|), so every grid sees the same incident pulse, peaked
at z0 at t = 0. Reference: Richardson (4 H10 - H20) / 3 on the 20 nm node planes. No interpolation between nodes.
Arrival time t_a(z): centroid of |E(z, t)|^2 within +-1.5 FWHM of its peak. Offsets on the 60 nm node planes (shared by
every grid). Phase-velocity error: phase slope dphi/dz of H at the centre frequency over the stack interior vs the
reference. Group-delay error: slope of t_a - t_a,ref over the stack interior (fs per um) and its value at the stack top.
usage: python race_movie.py --tag _g240 --lam 420 [--tau 14] [--name race_420]"""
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
ap.add_argument("--tag", required=True)
ap.add_argument("--lam", type=float, default=420.0)
ap.add_argument("--tau", type=float, default=14.0, help="intensity FWHM (fs)")
ap.add_argument("--name", default="")
ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--hold", type=float, default=2.5)
ap.add_argument("--zoom", type=float, default=2.5, help="half width (um) of the carrier zoom")
ap.add_argument("--no-movie", action="store_true")
ap.add_argument("--three", action="store_true", help="ref / learned 60 / classical 60 only")
ap.add_argument("--big", action="store_true", help="enlarged zoom panels (implies --three)")
ap.add_argument("--stop-before", type=float, default=2.5, help="last frame: reference peak this far (um) below the stack top")
a = ap.parse_args()
t0 = time.time()
D = fs.ROOT / "runs" / "field_figs" / "race"
OUT = fs.ROOT / "runs" / "field_figs" / "movies"
name = a.name or f"race_{a.lam:g}"
C = 299792.458                                                                   # nm * THz
info = json.load(open(D / f"race_run{a.tag}_info.json"))
lam = np.array([float(v) for v in (D / "lambdas_race.txt").read_text().split(",")])
f = C / lam                                                                      # THz
f0 = C / a.lam
sig_t = a.tau / (2 * np.sqrt(np.log(2)))                                         # |E|^2 ~ exp(-t^2 / sig_t^2)
sig_f = 1 / (2 * np.pi * sig_t) * 1e3                                            # THz (field spectrum exp(-(f-f0)^2/(2 sig_f^2)))
band = np.abs(f - f0) < 3.6 * sig_f
G = np.where(band, np.exp(-(f - f0) ** 2 / (2 * sig_f ** 2)), 0.0)
df = np.median(np.diff(np.sort(f[band])))
assert band.sum() > 20 and 1e3 / df > info["T_fs"], "comb too coarse or band empty"
G = G / G.sum()

L = {}
for dx in (60, 20, 10):
    d = np.load(D / f"race_dx{dx}{a.tag}.npz")
    for k in d.files:
        if k.startswith("H_"):
            L[k[2:]] = (d["z_nodes"] * 1e-3, d[k])
    if dx == 60:
        ks = d["k_slab"]
        Z60 = d["z_nodes"] * 1e-3
z10, h10 = L["yee10"]
z20, h20 = L["yee20"]
assert np.allclose(z10[::2], z20)
L["ref"] = (z20, (4 * h10[:, ::2] - h20) / 3)
HUM = info["H_nm"] * 1e-3
MODELS = [("ref", "reference (Richardson 10/20 nm)", fs.INK), ("learned60", "learned 60 nm", fs.OURS),
          ("classical60", "classical 60 nm", fs.META), ("yee20", "corrected 20 nm", fs.HOST)]
if "plain60" in L:
    MODELS.append(("plain60", "plain Yee 60 nm (no dispersion correction)", "#9a6fb0"))

if a.big:
    a.three = True
if a.three:
    MODELS = MODELS[:3]
vg = C * 1e-6 / 2.3                                                              # um per fs, rough (SiN group index ~2.3)
t_end = (HUM + 1.5) / vg + 3 * a.tau
t_cap = 1e3 / df - 4 * a.tau                                                     # synthesis is periodic in 1 / df
tt = np.arange(-3 * a.tau, min(t_end + 250.0, t_cap), 0.2)
PH = np.exp(-2j * np.pi * np.outer(tt, f[band]) * 1e-3)                          # (Nt, Fb), f in THz, t in fs


def synth(h, times=None):
    ph = PH if times is None else np.exp(-2j * np.pi * np.outer(times, f[band]) * 1e-3)
    return ph @ (G[band, None] * h[band])                                        # (Nt, Nz)


def arrival(E):
    I = np.abs(E) ** 2
    kp = I.argmax(0)
    tp = tt[kp]
    w = (np.abs(tt[:, None] - tp[None]) < 1.5 * a.tau) * I
    out = (w * tt[:, None]).sum(0) / w.sum(0)
    ok = (tp > tt[0] + 2 * a.tau) & (tp < tt[-1] - 2 * a.tau)                     # pulse inside the synthesis window
    return np.where(ok, out, np.nan)


S, TA = {}, {}
for key, _, _ in MODELS:
    z, h = L[key]
    S[key] = synth(h)
    TA[key] = arrival(S[key])


def on60(key, arr):
    z = L[key][0]
    idx = np.searchsorted(z, Z60 - 1e-9)
    assert np.allclose(z[idx], Z60)
    return arr[..., idx]


inside = (Z60 >= 0.1 * HUM) & (Z60 <= 0.95 * HUM)
k_top = int(np.argmin(np.abs(Z60 - HUM)))
i0 = int(np.argmin(np.abs(f - f0)))
nums = dict(H_um=HUM, period_nm=info["period_nm"], line_nm=info.get("line_nm", 0), line_dir=info.get("line_dir"),
            lam0_nm=a.lam, tau_fwhm_fs=a.tau, sigma_f_THz=sig_f, band_nm=[float(lam[band].min()), float(lam[band].max())],
            note="offset = model - reference; positive time offset = arrives later (lags)", models={})
ta_ref = on60("ref", TA["ref"])
k_ref = np.polyfit(Z60[inside], np.unwrap(on60("ref", np.angle(L["ref"][1][i0])))[inside], 1)[0]
transit = ta_ref[k_top] - ta_ref[int(np.argmin(np.abs(Z60)))]
nums["reference"] = dict(transit_stack_fs=float(transit), group_index=float(transit * C * 1e-6 / HUM),
                         phase_index=float(k_ref / (2 * np.pi / (a.lam * 1e-3))))
z_ref_pk = Z60[inside]
for key, _, _ in MODELS[1:]:
    dt = on60(key, TA[key]) - ta_ref
    kk = np.polyfit(Z60[inside], np.unwrap(on60(key, np.angle(L[key][1][i0])))[inside], 1)[0]
    v = inside & np.isfinite(dt)
    slope = np.polyfit(Z60[v], dt[v], 1)[0]
    vpe = k_ref / kk - 1
    nums["models"][key] = dict(group_delay_error_fs_per_um=float(slope), fit_range_um=[float(Z60[v].min()), float(Z60[v].max())], offset_at_stack_top_fs=float(dt[k_top]),
                               offset_at_stack_top_pulse_lengths=float(dt[k_top] / a.tau),
                               phase_velocity_error=float(vpe), phase_index=float(kk / (2 * np.pi / (a.lam * 1e-3))),
                               leads_or_lags="lags" if dt[k_top] > 0 else "leads",
                               offset_at_stack_top_um_in_slab=float(dt[k_top] * C * 1e-6 / nums["reference"]["group_index"]))
nums["seconds_analysis"] = time.time() - t0
print(json.dumps(nums, indent=1))
json.dump(nums, open(D / f"{name}_numbers.json", "w"), indent=1)
if a.no_movie:
    raise SystemExit

import matplotlib  # noqa: E402
matplotlib.rcParams["animation.ffmpeg_path"] = mu.ffmpeg_path()
from matplotlib.animation import FFMpegWriter  # noqa: E402
fs.apply()
nr = len(MODELS)
W, RH = 183.0, (30.0 if a.big else 17.0)
AX, AZ = ((14, 52), (74, 104)) if a.big else ((14, 118), (140, 38))
Hfig = 16 + nr * (RH + 3) + 30
fig = fs.figure(Hfig, W)
zlo, zhi = -0.8, HUM + 1.2
AMAX = 1.05 * float(np.abs(S["ref"][:, (L["ref"][0] > zlo) & (L["ref"][0] < zhi)]).max())
axs, axz, lines = [], [], {}
for r, (key, lab, col) in enumerate(MODELS):
    y0 = Hfig - 12 - (r + 1) * (RH + 3) + 3
    ax = fs.axes_mm(fig, AX[0], y0, AX[1], RH)
    az = fs.axes_mm(fig, AZ[0], y0, AZ[1], RH)
    for x_ in (ax, az):
        x_.axvspan(0, HUM, color="0.93", lw=0)
        x_.set_ylim(-AMAX, AMAX)
        x_.set_yticks([-1, 0, 1])
        if x_ is az:
            x_.set_yticklabels([])
    z = L[key][0]
    c1, = ax.plot(z, np.zeros_like(z), color=col, lw=0.25, alpha=0.6)
    e1, = ax.plot(z, np.zeros_like(z), color=col, lw=1.0)
    c2, = az.plot(z, np.zeros_like(z), color=col, lw=0.7, marker="." if key.endswith("60") else None, ms=1.5)
    e2, = az.plot(z, np.zeros_like(z), color=col, lw=1.0, alpha=0.6)
    v1 = ax.axvline(0, color="k", ls="--", lw=0.6)
    v2 = az.axvline(0, color="k", ls="--", lw=0.6)
    tx = ax.text(0.005, 0.95, lab, transform=ax.transAxes, ha="left", va="top", fontsize=fs.FS["tiny"], color=col)
    to = ax.text(0.995, 0.95, "", transform=ax.transAxes, ha="right", va="top", fontsize=fs.FS["tiny"], color=col,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.4))
    ax.set_xlim(zlo, zhi)
    if r < nr - 1:
        ax.set_xticklabels([])
        az.set_xticklabels([])
    else:
        ax.set_xlabel("$z$ (μm)   (grey: SiN; dashed: reference envelope peak)", labelpad=1)
        az.set_xlabel("$z$ (μm), zoom on the reference peak", labelpad=1)
    if r == 0:
        ax.set_ylabel("Re $E_x$, $|E_x|$", labelpad=1)
    lines[key] = (c1, e1, c2, e2, v1, v2, to, az)
ax_d = fs.axes_mm(fig, 14, 8, 118, 17)
for key, lab, col in MODELS[1:]:
    if key == "plain60":
        continue
    ax_d.plot(Z60, on60(key, TA[key]) - ta_ref, color=col, lw=0.9, label=lab)
ax_d.axhline(0, color=fs.INK, lw=0.5)
ym = max(float(np.nanmax(np.abs((on60(k_, TA[k_]) - ta_ref)[(Z60 >= 0) & (Z60 <= HUM)]))) for k_, _, _ in MODELS[1:] if k_ != "plain60")
ax_d.set_ylim(-1.3 * ym, 1.3 * ym)
if "plain60" in L and not a.three:
    ax_d.text(0.99, 0.04, f"plain Yee 60 nm off scale: {nums['models']['plain60']['group_delay_error_fs_per_um']:+.1f} fs/μm",
              transform=ax_d.transAxes, ha="right", va="bottom", fontsize=fs.FS["tiny"] - 0.8, color="#9a6fb0")
ax_d.axvspan(0, HUM, color="0.93", lw=0)
ax_d.set(xlim=(zlo, zhi), xlabel="$z$ (μm)", ylabel="arrival offset (fs)")
ax_d.legend(loc="upper left", fontsize=fs.FS["tiny"] - 0.8, ncol=2, frameon=False)
mk = ax_d.axvline(0, color="k", ls="--", lw=0.5)
lab_t = fig.text(0.01, (Hfig - 5) / Hfig, "", ha="left", va="center", fontsize=fs.FS["small"])
desc = ("narrowband pulse, %g nm, %g fs FWHM, normal incidence on a %s, %.1f μm of SiN; "
        "same incident pulse for every grid" % (a.lam, a.tau,
                                                "uniform SiN slab" if not nums["line_nm"] else
                                                f"SiN line grating ({nums['line_nm']} nm lines, {nums['period_nm']} nm period) extruded",
                                                HUM))
fig.text(0.99, (Hfig - 5) / Hfig, desc, ha="right", va="center", fontsize=fs.FS["tiny"] - 0.5, color=fs.MUTED)
zr_full = L["ref"][0]


def draw(t):
    ph = np.exp(-2j * np.pi * f[band] * 1e-3 * t)
    Eref = (G[band] * ph) @ L["ref"][1][band]
    env = np.abs(Eref)
    zp = zr_full[int(env.argmax())]
    j = int(np.argmin(np.abs(Z60 - zp)))
    for key, _, _ in MODELS:
        z, h = L[key]
        E = (G[band] * ph) @ h[band]
        c1, e1, c2, e2, v1, v2, to, az = lines[key]
        c1.set_ydata(E.real)
        e1.set_ydata(np.abs(E))
        c2.set_ydata(E.real)
        e2.set_ydata(np.abs(E))
        v1.set_xdata([zp, zp])
        v2.set_xdata([zp, zp])
        az.set_xlim(zp - a.zoom, zp + a.zoom)
        if key != "ref":
            zm = z[int(np.abs(E).argmax())]
            dtv = on60(key, TA[key])[j] - ta_ref[j]
            to.set_text(f"peak offset {zm - zp:+.2f} μm" + (f", arrival {dtv:+.1f} fs" if np.isfinite(dtv) else ""))
    mk.set_xdata([zp, zp])
    lab_t.set_text(f"t = {t:6.1f} fs")


t_start, t_stop = 0.0, float(ta_ref[int(np.argmin(np.abs(Z60 - (HUM - a.stop_before))))])
nfr = int(a.fps * a.seconds)
times = np.linspace(t_start, t_stop, nfr)
draw(times[-1])
fig.savefig(OUT / f"{name}_poster.png", dpi=200)
w = FFMpegWriter(fps=a.fps, codec="libx264", bitrate=-1,
                 extra_args=["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-crf", "20"])
t1 = time.time()
with w.saving(fig, str(OUT / f"{name}.mp4"), 150):
    for t in times:
        draw(t)
        w.grab_frame()
    for _ in range(int(a.hold * a.fps)):
        w.grab_frame()
inf = dict(movie=f"{name}.mp4", frames=nfr + int(a.hold * a.fps), fps=a.fps, duration_s=a.seconds + a.hold,
           seconds_render=time.time() - t1, mp4_mb=(OUT / f"{name}.mp4").stat().st_size / 2 ** 20)
json.dump(inf, open(OUT / f"{name}_info.json", "w"), indent=1)
print(json.dumps(inf))
