"""Fig. 2 (panels a, b) and Supplementary Fig. dispfit (old panels c, d, now a, b): dispersion of light and of the medium on the SiN problem. (a) Largest phase-velocity error over all directions
against cells per wavelength, diagonal against fitted operators of the 60 nm grid. (b) The same over the band in air, silica
and SiN. (c) Index of SiN and of its discrete Lorentz fits. (d) Phase error of the transmission of a 3.84 um SiN slab with
respect to the transfer matrix for the plain and dispersion-optimized reference grids.
usage: python fig2_dispersion.py"""
import numpy as np

import figstyle as fs

fs.apply()
D = fs.read_json(fs.FIGDATA / "dispersion_sin.json")
Fm = fs.read_json(fs.ROOT / "tmp" / "sin" / "film_tmm.json")
fig = fs.figure(48, width_mm=120)                                   # one column: (a, b)
XS = [12, 70, 12, 70]
W, H, B = 44, 33, 9.5

# (a) error against cells per wavelength
ax = fs.axes_mm(fig, XS[0], B, W, H)
c = D["curves"]["SiN"]
ax.loglog(c["ppw"], c["yee"], "--", color=fs.META, label="diagonal")
ax.loglog(c["ppw"], c["learned"], "-", color=fs.OURS, label="fitted $K_0$, $N_0$")
ax.axvline(420 / 2.09 / 60, color=fs.MUTED, lw=0.5, ls=":")
ax.text(420 / 2.09 / 60 * 1.06, 2.2e-5, "420 nm", fontsize=fs.FS["tiny"], color=fs.MUTED, rotation=90, va="bottom")
ax.set(xlabel="Cells per wavelength in SiN", ylabel="Phase-velocity error", xlim=(2.6, 40), ylim=(1.5e-5, 1))
ax.set_xticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"])
ax.minorticks_off()
ax.legend(loc="upper right")
fs.letter(fig, 1, 45.5, "a")

# (b) over the band
ax = fs.axes_mm(fig, XS[1], B, W, H)
for name, ls in (("SiN", "-"), ("SiO2", "--"), ("air", ":")):
    b = D["band"][name]
    ax.semilogy(b["lam"], b["yee"], ls, color=fs.META)
    ax.semilogy(b["lam"], b["learned"], ls, color=fs.OURS)
for lab, ls in (("SiN", "-"), ("silica", "--"), ("air", ":")):
    ax.plot([], [], ls, color=fs.MUTED, label=lab)
ax.set(xlabel="Wavelength (nm)", ylabel="Phase-velocity error", xlim=(420, 670), ylim=(5e-4, 0.4))
ax.legend(loc="upper right", ncol=3, columnspacing=0.8, handlelength=1.6)
ax.text(428, 0.2, "diagonal", fontsize=fs.FS["tiny"], color=fs.META, va="bottom", ha="left")
ax.text(428, 3.8e-3, "fitted", fontsize=fs.FS["tiny"], color=fs.OURS, va="bottom", ha="left")
fs.letter(fig, 59, 45.5, "b")

fs.save(fig, "fig2_dispersion")

# Supplementary figure: (a) index of SiN and its pole fits, (b) phase error of the reference grids
D = fs.read_json(fs.FIGDATA / "dispersion_sin.json")
Fm = fs.read_json(fs.ROOT / "tmp" / "sin" / "film_tmm.json")
fig = fs.figure(48, width_mm=120)

# (c) index
ax = fs.axes_mm(fig, XS[2], B, W, H)
P = D["poles"]
L = np.array(P["lam"])
ax.plot(L, P["n_luke"], color=fs.INK, label="Sellmeier")
ax.plot(L[::25], (np.array(P["n_luke"]) + np.array(P["60"]["dn"]))[::25], "o", color=fs.OURS, ms=2.6, mfc="none", label="fit, 60 nm grid")
ax.set(xlabel="Wavelength (nm)", ylabel="Refractive index of SiN", xlim=(400, 700), ylim=(1.94, 2.12))
ax.legend(loc="upper right")
ins = ax.inset_axes([0.3, 0.1, 0.65, 0.3])
for dx, col, ls in (("60", fs.OURS, "-"), ("20", fs.HOST, "--"), ("10", fs.REF, ":")):
    ins.plot(L, np.array(P[dx]["dn"]) * 1e4, ls, color=col, lw=0.7)
ins.set_xlim(400, 700)
ins.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
ins.set_xticks([400, 550, 700], [])
ins.set_ylabel(r"$\Delta n\ (10^{-4})$", fontsize=fs.FS["tiny"], labelpad=1)
fs.letter(fig, 1, 45.5, "a")

# (d) transmission phase of the slab
ax = fs.axes_mm(fig, XS[3], B, W, H)
R = Fm["results"]["slab 3840"]
lam = Fm["lambdas"]
for k, col, ls, m, lab in (("plain 20 nm", fs.HOST, "--", "o", "standard 20"), ("corrected 20 nm", fs.HOST, "-", "o", "corrected 20"),
                           ("plain 10 nm", fs.REF, "--", "s", "standard 10"), ("corrected 10 nm", fs.REF, "-", "s", "corrected 10"),
                           ("corrected Richardson", fs.INK, "-", "^", "Richardson")):
    ax.semilogy(lam, np.abs(R[k]["phase_deg"]).clip(0.02), ls, color=col, marker=m, ms=2.2, lw=0.8, label=lab)
ax.set(xlabel="Wavelength (nm)", ylabel="Phase error (degrees)", xlim=(415, 675), ylim=(0.01, 3000))
ax.legend(loc="upper right", ncol=2, fontsize=fs.FS["tiny"], columnspacing=0.7, handlelength=1.5)
fs.letter(fig, 59, 45.5, "b")
fs.save(fig, "figS_dispfit")
