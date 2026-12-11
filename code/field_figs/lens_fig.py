"""Draft panel for Fig. 6: Re Ex(x, z) on the mirror plane y = 0 through the 16-layer D = 10 um lens (lens_fields.py
output), 20 nm verification grid above the learned 60 nm grid, at three wavelengths; below the device top + 480 nm
(exit plane) the harmonic FDTD field (periodic cell), above it the angular spectrum of the exit-plane field
restricted to the lens aperture (isolated lens, as fig6_focus.py / focus_maps.py), up to beyond the focus
f = 5.1 um. Fields normalized per wavelength by the peak |Ex| on the axis of the 20 nm grid. Bottom row: on-axis
|Ex|^2 of both grids. Numbers (lens_numbers.json): relative L2 difference of the complex Ex, learned vs 20 nm,
(i) FDTD part z in [-H - clad, 0.48] um at the 60 nm sample points (co-located with 20 nm samples), (ii)
propagated part, |x| <= 6 um, z in [0.48, 8] um; axial focus position and peak ratio.
usage: python lens_fig.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402

D = fs.ROOT / "runs" / "field_figs"
L = {dx: np.load(D / f"lens_D10L16_dx{dx}.npz") for dx in (60, 20)}
GAP, XW, ZMAX = 0.48, 6.0, 8.0
R, F = float(L[20]["diam_um"]) / 2, float(L[20]["focal_um"])
TOP = float(L[20]["top_nm"]) * 1e-3
lam = [float(v) for v in L[20]["lam_nm"]]
zs = np.arange(GAP, ZMAX + 1e-9, 0.02)                                       # above the device top (um)


def full_exit(Eq):
    """Quarter Ex (Nq+1, Nq+1) [y, x] -> full plane (2Nq, 2Nq), x = (i - Nq + 1/2) h, y = (j - Nq) h (focus_maps)."""
    Nq = Eq.shape[-1] - 1
    row = np.concatenate([Eq[:, Nq - 1::-1], Eq[:, :Nq]], 1)
    return np.concatenate([row[Nq:0:-1], row[:Nq]], 0)


def propagate(Eq, h, lam_um):
    """Complex Ex on y = 0, |x| <= XW, at heights zs above the top, from the aperture-limited exit field (focus_maps)."""
    Nq = Eq.shape[-1] - 1
    n, pad = 2 * Nq, 4 * Nq
    o, c0 = n // 2, 2 * Nq
    x_, y_ = (np.arange(n) - Nq + 0.5) * h, (np.arange(n) - Nq) * h
    r = np.hypot(*np.meshgrid(x_, y_))
    kx = 2 * np.pi * np.fft.fftfreq(pad, h)
    kk = np.add.outer(kx ** 2, kx ** 2)
    k = 2 * np.pi / lam_um
    kz = np.sqrt(np.clip(k ** 2 - kk, 0, None))
    prop = kk < k ** 2
    P = np.zeros((pad, pad), complex)
    P[o:o + n, o:o + n] = full_exit(Eq) * (r <= R)
    Fk = np.fft.fft2(np.fft.ifftshift(P)) * np.exp(-1j * kx * h / 2)[None, :]
    xw = int(round(XW / h))
    out = np.empty((len(zs), 2 * xw + 1), complex)
    for i, z in enumerate(zs):
        u = np.fft.fftshift(np.fft.ifft2(Fk * np.exp(1j * kz * (z - GAP)) * prop))
        out[i] = u[c0, c0 - xw:c0 + xw + 1]
    return np.arange(-xw, xw + 1) * h, out


def near(dx):
    """FDTD Ex (P, x) on y = 0 mirrored to x < 0, its x and z (um, from the device top)."""
    d = L[dx]
    Nq = int(d["Nq"])
    h = dx * 1e-3
    xz = d["xz"][:, :, :Nq]                                                   # (lam, P, Nq): x = (i + 1/2) h
    xs = (np.arange(Nq) + 0.5) * h
    full = np.concatenate([xz[:, :, ::-1], xz], -1)
    x = np.concatenate([-xs[::-1], xs])
    z = d["z_nodes"] * 1e-3 - TOP
    return x, z, full


NEAR = {dx: near(dx) for dx in (60, 20)}
PROP = {}
for dx in (60, 20):
    d = L[dx]
    li = [int(np.argmin(np.abs(d["lam_all"] - v))) for v in lam]
    PROP[dx] = [propagate(d["exit_quarter"][i], dx * 1e-3, lam[j] * 1e-3) for j, i in enumerate(li)]

nums = dict(design=str(fs.ROOT / "runs_pod" / "highna_learned_h1920" / "lh19d10L16"), lam_nm=lam, focal_um=F, D_um=2 * R,
            run_info={str(dx): json.loads(str(L[dx]["info"])) for dx in (60, 20)},
            fom_mean={str(dx): float(L[dx]["fom"].mean()) for dx in (60, 20)}, per_lambda={})
NORM = []
for j, lv in enumerate(lam):
    x20, p20 = PROP[20][j]
    x60, p60 = PROP[60][j]
    c20, c60 = len(x20) // 2, len(x60) // 2
    ax20, ax60 = np.abs(p20[:, c20]) ** 2, np.abs(p60[:, c60]) ** 2
    NORM.append(float(np.sqrt(ax20.max())))
    # propagated part: compare on the 60 nm x samples (every third 20 nm sample, both from x = 0)
    p20s = p20[:, c20 - 3 * c60:c20 + 3 * c60 + 1:3]
    rel_prop = float(np.linalg.norm(p60 - p20s) / np.linalg.norm(p20s))
    # FDTD part: 60 nm Ex at x = (i + 1/2) 60 nm = 20 nm sample 1 + 3 i; z nodes shared (every third 20 nm plane)
    xn60, zn60, f60 = NEAR[60]
    xn20, zn20, f20 = NEAR[20]
    k20 = np.array([int(np.argmin(np.abs(zn20 - z))) for z in zn60])
    i20 = np.array([int(np.argmin(np.abs(xn20 - x))) for x in xn60])
    assert np.abs(xn20[i20] - xn60).max() < 1e-9 and np.abs(zn20[k20] - zn60).max() < 1e-9
    msk = (zn60 >= -TOP) & (zn60 <= GAP + 1e-9)
    a60, a20 = f60[j][msk], f20[j][k20[msk]][:, i20]
    rel_near = float(np.linalg.norm(a60 - a20) / np.linalg.norm(a20))
    nums["per_lambda"][f"{lv:g}"] = dict(
        rel_l2_propagated=rel_prop, rel_l2_fdtd_window=rel_near,
        z_focus_20nm_um=float(zs[ax20.argmax()]), z_focus_learned_um=float(zs[ax60.argmax()]),
        peak_ratio_learned_over_20nm=float(ax60.max() / ax20.max()))
json.dump(nums, open(D / "lens_numbers.json", "w"), indent=1)
print(json.dumps(nums["per_lambda"], indent=0))

# ---------------------------------------------------------------- figure
fs.apply()
fig = fs.figure(126)
PW, PH = 47.0, 40.0
X0s = [14, 14 + PW + 5, 14 + 2 * (PW + 5)]
ROWS = [(20, "20 nm verification", fs.HOST), (60, "learned 60 nm", fs.OURS)]
for j, lv in enumerate(lam):
    for i, (dx, lab, col) in enumerate(ROWS):
        ax = fs.axes_mm(fig, X0s[j], 79 - i * (PH + 3.5) + 0.0, PW, PH)
        xn, zn, fn = NEAR[dx]
        m = (zn >= -TOP - 0.3) & (zn <= GAP + 1e-9)
        h = dx * 1e-3
        im = ax.imshow(np.real(fn[j][m]) / NORM[j], origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                       extent=(xn[0] - h / 2, xn[-1] + h / 2, zn[m][0] - h / 2, zn[m][-1] + h / 2), interpolation="nearest")
        xp, pp = PROP[dx][j]
        ax.imshow(np.real(pp) / NORM[j], origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                  extent=(xp[0] - h / 2, xp[-1] + h / 2, zs[0], zs[-1]), interpolation="nearest")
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
            ax.text(0.03, 0.97, lab, transform=ax.transAxes, ha="left", va="top", fontsize=fs.FS["tiny"], color=col,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))
        else:
            ax.set_yticklabels([])
        if i == 1:
            r = nums["per_lambda"][f"{lv:g}"]["rel_l2_propagated"]
            ax.text(0.97, 0.97, f"{100 * r:.1f}%", transform=ax.transAxes, ha="right", va="top", fontsize=fs.FS["tiny"],
                    color=fs.OURS, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))
        if j == 2 and i == 0:
            ax.text(XW * 0.95, F + 0.15, "$f$", ha="right", va="bottom", fontsize=fs.FS["tiny"])
            ax.text(XW * 0.95, GAP - 0.12, "exit plane", ha="right", va="top", fontsize=fs.FS["tiny"] - 0.8, color="0.2")
cax = fs.axes_mm(fig, X0s[2] + PW + 2, 79 - PH - 3.5, 1.6, 2 * PH + 3.5)
cb = fig.colorbar(im, cax=cax)
cb.set_label("Re $E_x$ / axial peak of 20 nm", fontsize=fs.FS["tiny"], labelpad=1)
cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
fs.letter(fig, 1, 79 + PH + 2.5, "a")
for j, lv in enumerate(lam):
    ax = fs.axes_mm(fig, X0s[j], 8.5, PW, 13.5)
    for dx, lab, col in ROWS:
        xp, pp = PROP[dx][j]
        ax.plot(zs, np.abs(pp[:, len(xp) // 2]) ** 2 / NORM[j] ** 2, color=col, lw=0.9 if dx == 20 else 0.8,
                ls="-" if dx == 20 else "--", label=lab)
    ax.axvline(F, color="0.3", lw=0.4, ls=":")
    ax.set(xlim=(GAP, ZMAX), ylim=(0, 1.1))
    ax.set_xlabel("$z$ on axis (μm)", labelpad=1)
    if j == 0:
        ax.set_ylabel("$|E_x|^2$", labelpad=1)
        ax.legend(loc="upper left", fontsize=fs.FS["tiny"], handlelength=1.6)
    else:
        ax.set_yticklabels([])
fs.letter(fig, 1, 24.5, "b")
for ext, kw in (("pdf", dict(dpi=fs.RASTER_DPI)), ("png", dict(dpi=300))):
    fig.savefig(D / f"field_lens_xz.{ext}", format=ext, **kw)
print("saved", D / "field_lens_xz")
