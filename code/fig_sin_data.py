"""Data of the dispersion figure for the SiN study, output paper/figdata/dispersion_sin.json: largest relative phase-velocity
error over all directions against cells per wavelength for the diagonal (Yee) and the fitted operators of the 60 nm grid
(k0n0_coarse_sin.json) in air, silica and SiN, the same over the band, and the discrete Lorentz fits of the SiN index.
usage: python fig_sin_data.py"""
import json
from pathlib import Path

import numpy as np

from disp_theory import ball, omegas
import sin

FIT = json.load(open(Path(__file__).with_name("k0n0_coarse_sin.json")))["60"]
FINE = json.load(open(Path(__file__).with_name("k0n0_fine_sin.json")))
DT = FIT["dt"]
out = dict(dt=DT, curves={}, band={}, poles={})


def err(ppw, n, ck, cn, dt):
    k = ball(2 * np.pi / ppw, 6, 16, 16)
    kk = k[np.isclose(np.linalg.norm(k, axis=1), 2 * np.pi / ppw)]
    w, *_ = omegas(kk, ck, cn, dt / n)
    return float(np.abs(w / np.linalg.norm(kk, axis=1)[:, None] - 1).max())


lam = np.arange(420, 671, 10.0)
for name, nf in (("air", lambda L: 1.0 + 0 * L), ("SiO2", lambda L: 1.444 + 0 * L), ("SiN", sin.n_sin)):
    n0 = float(nf(np.array(540.0)))
    ppws = np.geomspace(2.6, 40, 40)
    out["curves"][name] = dict(n=n0, ppw=ppws.tolist(), yee=[err(p, n0, np.zeros(6), np.zeros(6), DT) for p in ppws],
                               learned=[err(p, n0, np.array(FIT["k0"]), np.array(FIT["n0"]), DT) for p in ppws])
    out["band"][name] = dict(lam=lam.tolist(),
                             yee=[err(L / float(nf(np.array(L))) / 60, float(nf(np.array(L))), np.zeros(6), np.zeros(6), DT) for L in lam],
                             learned=[err(L / float(nf(np.array(L))) / 60, float(nf(np.array(L))), np.array(FIT["k0"]), np.array(FIT["n0"]), DT) for L in lam])
    print(name, "band max error: Yee", max(out["band"][name]["yee"]), "fitted", max(out["band"][name]["learned"]))
out["stability"] = {k: FIT.get(k) for k in ("fK_min", "fN_min", "certificate", "m_err", "fitted")}
out["fine_stability"] = {dx: {k: FINE[dx].get(k) for k in ("dt", "fK_min", "fN_min", "certificate", "m_err", "fitted")} for dx in ("20", "10")}
L = np.linspace(400, 700, 301)
out["poles"]["lam"] = L.tolist()
out["poles"]["n_luke"] = sin.n_sin(L).tolist()
for dx, dt in ((60, DT), (20, FINE["20"]["dt"]), (10, FINE["10"]["dt"])):
    ei, coef, e = sin.fit_poles(dx, dt)
    w = 2 * np.pi * dx / L
    Wd2 = (2 / dt * np.sin(w * dt / 2)) ** 2
    n = np.sqrt(ei + sum(S / (w2 - Wd2) for S, w2 in coef))
    out["poles"][str(dx)] = dict(eps_inf=ei, coef=coef, max_dn=e, dn=(n - sin.n_sin(L)).tolist())
    print(dx, "eps_inf", ei, "coef", coef, "max |dn|", e)
json.dump(out, open(Path(__file__).parent.parent / "paper" / "figdata" / "dispersion_sin.json", "w"), indent=1)
print(out["stability"])
print(out["fine_stability"])
