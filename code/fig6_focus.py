"""Fig. 6: focus of the 16-layer lens (D = 10 um, f = 5.1 um, H = 1.92 um, NA 0.7) over 420-670 nm, 20 nm exit fields. (a) Intensity
in the x-z plane at three wavelengths, relative to the focus of an ideal lens. (b) Focal plane. (c) Focal intensity over the band for
1, 4, 8 and 16 layers and for a lens without group-delay correction. (d) Focusing efficiency. (e) Spot width relative to the diffraction limit.
(f) Axial position of the focus, in depths of focus.
usage: python fig6_focus.py"""
import numpy as np

import figstyle as fs

fs.apply()
T = fs.read_json(fs.FIGDATA / "lens_table.json")
pick = lambda case, nl, arm: next(r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == arm)
CASE = "D10, H 1.92"
r16 = pick(CASE, 16, "learned")
Mp = fs.read_npz(fs.ROOT / "runs_pod" / r16["path"] / "focus_maps_20nm.npz")
fig = fs.figure(95)
lamc = Mp["lam_nm"]
x, z = Mp["x"], Mp["z"]
vmax = 1.0
for j, L in enumerate(lamc):
    ax = fs.axes_mm(fig, 10 + j * 28.5, 49, 26.5, 36)
    im = ax.imshow(Mp["XZ"][j], origin="lower", aspect="auto", extent=(x[0], x[-1], z[0], z[-1]), cmap=fs.FIELD_CMAP, vmin=0, vmax=vmax, interpolation="bilinear")
    ax.axhline(float(Mp["f"]), color=fs.MUTED, lw=0.4, ls=":")
    ax.set_title(f"{L:.0f} nm", fontsize=fs.FS["small"], pad=1.5)
    ax.set_xlabel("$x$ (μm)", labelpad=1)
    if j == 0:
        ax.set_ylabel("$z$ (μm)", labelpad=1)
    else:
        ax.set_yticklabels([])
fs.letter(fig, 1, 89, "a")
cax = fs.axes_mm(fig, 96, 49, 1.6, 36)
cb = fig.colorbar(im, cax=cax)
cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
cb.set_label("Intensity / ideal focus", fontsize=fs.FS["tiny"], labelpad=1)
w = 1.2
for j, L in enumerate(lamc):
    ax = fs.axes_mm(fig, 119 + j * 21.5, 59, 19.5, 19.5)
    ax.imshow(Mp["XY"][j], origin="lower", extent=(x[0], x[-1], x[0], x[-1]), cmap=fs.FIELD_CMAP, vmin=0, vmax=vmax, interpolation="bilinear")
    ax.set(xlim=(-w, w), ylim=(-w, w))
    ax.set_title(f"{L:.0f} nm", fontsize=fs.FS["small"], pad=1.5)
    ax.set_xlabel("$x$ (μm)", labelpad=1)
    if j == 0:
        ax.set_ylabel("$y$ (μm)", labelpad=1)
    else:
        ax.set_yticklabels([])
fs.letter(fig, 108.5, 89, "b")

XS = [15.5, 60.5, 105.5, 150.5]
Wd, Hd, B = 30, 28, 9
SHADES = {1: fs.BLUES[0], 4: fs.BLUES[1], 8: fs.BLUES[2], 16: fs.BLUES[3]}
rows = {nl: pick(CASE, nl, "learned") for nl in (1, 4, 8, 16)}
lam = np.array(r16["metrics"]["lam_nm"])

ax = fs.axes_mm(fig, XS[0], B, Wd, Hd)
for nl, r in rows.items():
    ax.plot(lam, r["metrics"]["focal_ratio"], color=SHADES[nl])
ax.plot(lam, r16["metrics"]["chromatic"], "--", color=fs.META)
ax.text(462, 0.03, "no correction", fontsize=fs.FS["tiny"], color=fs.META, ha="left", va="bottom")
ax.set(xlabel="Wavelength (nm)", ylabel="Focal intensity\n/ ideal lens", xlim=(420, 670), ylim=(0, 1.05))
fs.letter(fig, 1, 39, "c")

ax = fs.axes_mm(fig, XS[1], B, Wd, Hd)
for nl, r in rows.items():
    ax.plot(lam, r["metrics"]["efficiency"], color=SHADES[nl])
ax.plot(lam, r16["metrics"]["eff_ideal"], ":", color=fs.INK, lw=0.8, label="ideal lens")
ax.set(xlabel="Wavelength (nm)", ylabel="Focusing efficiency", xlim=(420, 670), ylim=(0, 1.0))
ax.legend(loc="lower right")
fs.letter(fig, 47, 39, "d")

ax = fs.axes_mm(fig, XS[2], B, Wd, Hd)
limit = np.array(r16["metrics"]["fwhm_limit_um"])
for nl, r in rows.items():
    m = r["metrics"]
    ax.plot(lam, (np.array(m["fwhm_x"]) + np.array(m["fwhm_y"])) / 2 / limit, color=SHADES[nl], label=f"{nl} layer" + ("s" if nl > 1 else ""))
ax.axhline(1, color=fs.INK, lw=0.5, ls=":")
ax.set(xlabel="Wavelength (nm)", ylabel="Spot width / ($\\lambda$/2NA)", xlim=(420, 670), ylim=(0.8, 1.2))
ax.legend(loc="upper center", ncol=2, fontsize=fs.FS["tiny"], columnspacing=0.8, handlelength=1.2, handletextpad=0.4)
fs.letter(fig, 93, 39, "e")

ax = fs.axes_mm(fig, XS[3], B, Wd, Hd)
f = r16["f"]
dof = np.array(r16["metrics"]["dof_um"])
for nl, r in rows.items():
    ax.plot(lam, (np.array(r["metrics"]["z_peak"]) - f) / dof, color=SHADES[nl])
lam0 = 2 / (1 / 420 + 1 / 670)
ax.plot(lam, (f * lam0 / lam - f) / dof, "--", color=fs.META)
ax.axhspan(-0.5, 0.5, color=fs.GRID, lw=0, zorder=0)
ax.set(xlabel="Wavelength (nm)", ylabel="Focus shift\n/ depth of focus", xlim=(420, 670), ylim=(-1.6, 1.6))
fs.letter(fig, 139, 39, "f")
fs.save(fig, "fig6_focus")
