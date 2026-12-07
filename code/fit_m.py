"""Dispersion-optimized coupling of the Lorentz poles: the explicit scheme e' = K (g - M J), J' = S W (M e) - w0^2 P
with a symmetric stencil M of the K0 form has, in a homogeneous dispersive medium, the effective inverse permittivity
(eps_inf / f_K + chi(w) f_M^2)^-1 per component; with f_M^2 = 1 / f_K it is f_K / eps(w), so the dispersion
correction of K0 covers the whole permittivity, poles included, and the scheme keeps its energy (M enters field and
poles symmetrically). Fits the 6 coefficients of f_M by least squares of f_M^2 f_K - 1 over all directions up to the
shortest-wavelength wavenumber in the densest medium, with f_M > 0 on the Brillouin zone.
usage: python fit_m.py K0N0_JSON KEY N_MAX DX_NM [LMIN_NM] -> prints and stores "m" next to k0, n0"""
import json
import sys

import numpy as np
from scipy.optimize import least_squares

from disp_theory import ball, poly


def symbols(k, c):
    s = (2 * np.sin(k / 2)) ** 2
    sx, sy, sz = s[:, 0], s[:, 1], s[:, 2]
    return np.stack([poly(c, sx, sy, sz), poly(c, sy, sz, sx), poly(c, sz, sx, sy)], 1)


def fit_m(ck, n_max, dx, lmin=400.0):
    k = ball(2 * np.pi * n_max * dx / lmin, 30, 12, 12)
    g = np.linspace(-np.pi, np.pi, 17)
    G = np.stack([a.ravel() for a in np.meshgrid(g, g, g, indexing="ij")], 1)
    fK = symbols(k, ck)

    def res(c):
        r = (symbols(k, c) ** 2 * fK - 1).ravel()
        fM = symbols(G, c)
        return np.concatenate([r, 10 * np.clip(0.3 - fM, 0, None).ravel(), 10 * np.clip(fM - 1.5, 0, None).ravel()])

    x = np.zeros(6)
    for p in (2, 4, 8):
        x = least_squares(lambda c: np.sign(res(c)) * np.abs(res(c)) ** (p / 2), x, max_nfev=4000).x
    err = float(np.abs(symbols(k, x) ** 2 * fK - 1).max())
    fM = symbols(G, x)
    return x, err, float(fM.min()), float(fM.max())


if __name__ == "__main__":
    path, key, n_max, dx = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    lmin = float(sys.argv[5]) if len(sys.argv) > 5 else 400.0
    d = json.load(open(path))
    ck = np.array(d[key]["k0"])
    x, err, lo, hi = fit_m(ck, n_max, dx, lmin)
    k = ball(2 * np.pi * n_max * dx / lmin, 30, 12, 12)
    base = float(np.abs(1 / symbols(k, ck) - 1).max())
    print(f"{path}[{key}]: max |f_M^2 f_K - 1| {err:.1e} (M = I: {base:.1e}); f_M on the zone [{lo:.3f}, {hi:.3f}]")
    d[key]["m"] = x.tolist()
    d[key]["m_err"] = err
    json.dump(d, open(path, "w"), indent=1)
