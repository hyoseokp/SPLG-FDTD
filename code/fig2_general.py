"""Fig. 2: dispersion of the 60 nm grid for media of index 1 to 3.5 (stencils of code/general). (a) Largest phase-velocity error over all
directions against cells per wavelength, in media of index 2.0 and 3.5. (b) The largest error at the coarsest sampling used in this work
(3.5 cells per wavelength or a vacuum wavelength of 410 nm) against the index.
usage: python fig2_general.py"""
import json

import numpy as np

import figstyle as fs
from disp_theory import ball, omegas

F = fs.read_json(fs.ROOT / "code" / "general" / "k0n0_60_0.42.json")
rec = fs.FIGDATA / "dispersion_general.json"
if not rec.exists():
    z = np.zeros(6)
    def err(c, n, ppw, shell):
        k = ball(2 * np.pi / ppw, 24, 12, 12)
        if shell:                                                        # this number of cells exactly, not at least
            k = np.unique(np.round(k / np.linalg.norm(k, axis=1)[:, None], 9), axis=0) * 2 * np.pi / ppw
        w, *_ = omegas(k, np.array(c[0]), np.array(c[1]), F["dt"] / n)
        return float(np.abs(w / np.linalg.norm(k, axis=1)[:, None] - 1).max())
    S = dict(yee=(z, z), fitted=(F["k0"], F["n0"]))
    ppw, ns = np.geomspace(2.6, 40, 60), np.linspace(1, 3.6, 53)
    json.dump(dict(ppw=ppw.tolist(), curves={str(n): {k: [err(c, n, p, True) for p in ppw] for k, c in S.items()} for n in (2.0, 3.5)},
                   n=ns.tolist(), limit={k: [err(c, n, max(3.5, 410 / 60 / n), False) for n in ns] for k, c in S.items()}), open(rec, "w"))
D = fs.read_json(rec)
fs.apply()
fig = fs.figure(48, width_mm=120)
W, H, B = 44, 33, 9.5

ax = fs.axes_mm(fig, 12, B, W, H)
for n, ls in (("2.0", "-"), ("3.5", "--")):
    ax.loglog(D["ppw"], D["curves"][n]["yee"], ls, color=fs.META)
    ax.loglog(D["ppw"], D["curves"][n]["fitted"], ls, color=fs.OURS)
    ax.plot([], [], ls, color=fs.MUTED, label=f"$n={n}$")
ax.axvline(3.5, color=fs.MUTED, lw=0.5, ls=":")
ax.text(15, 1.2e-2, "Yee", fontsize=fs.FS["tiny"], color=fs.META)
ax.text(5.2, 2.2e-4, "fitted $K_0$, $N_0$", fontsize=fs.FS["tiny"], color=fs.OURS)
ax.set(xlabel="Cells per wavelength in the medium", ylabel="Phase-velocity error", xlim=(2.6, 40), ylim=(1.5e-5, 1))
ax.set_xticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"])
ax.minorticks_off()
ax.legend(loc="upper right")
fs.letter(fig, 1, 45.5, "a")

ax = fs.axes_mm(fig, 70, B, W, H)
ax.semilogy(D["n"], D["limit"]["yee"], color=fs.META)
ax.semilogy(D["n"], D["limit"]["fitted"], color=fs.OURS)
ax.text(2.6, 0.07, "Yee", fontsize=fs.FS["tiny"], color=fs.META)
ax.text(2.3, 4.6e-3, "fitted $K_0$, $N_0$", fontsize=fs.FS["tiny"], color=fs.OURS)
for n, lab in ((1.444, "silica"), (2.05, "SiN"), (3.48, "Si")):
    ax.axvline(n, color=fs.MUTED, lw=0.5, ls=":")
    ax.text(n - 0.03, 3.5e-4, lab, fontsize=fs.FS["tiny"], color=fs.MUTED, rotation=90, ha="right", va="bottom")
ax.set(xlabel="Refractive index", ylabel="Largest phase-velocity error", xlim=(1, 3.6), ylim=(3e-4, 0.4))
fs.letter(fig, 59, 45.5, "b")
fs.save(fig, "fig2_general")
i = [k for k, n in enumerate(D["n"]) if n <= 3.5001]
print("largest error for n <= 3.5: Yee %.4f, fitted %.5f" % tuple(max(D["limit"][k][j] for j in i) for k in ("yee", "fitted")))
