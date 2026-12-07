"""How large can the time step of the 60 nm scheme be? For each dt, fit the dispersion Hodges K0, N0 jointly for air,
silica and silicon nitride (largest relative phase-velocity error over all directions up to the 420 nm wavenumber),
with f_K >= 1 and f_N >= 0.05 on the whole Brillouin zone and the stability certificate dt^2 lambda_max / 4 <= CERT
in vacuum (the closure caps every tensor at the vacuum value). usage: python dt_scan.py [dt ...]"""
import json
import sys

import numpy as np
from scipy.optimize import least_squares

from disp_theory import ball, omegas

DX, LMIN, MEDIA, CERT = 60.0, 420.0, (1.0, 1.444, 2.0), 0.9


def bz_grid(n=17):
    g = np.linspace(-np.pi, np.pi, n)
    return np.stack([a.ravel() for a in np.meshgrid(g, g, g, indexing="ij")], 1)


def fit(dt, x0=None):
    ks = [(n, ball(2 * np.pi * n * DX / LMIN, 16, 8, 8)) for n in MEDIA]
    G = bz_grid()

    def res(c, p):
        ck, cn = c[:6], c[6:]
        r = []
        for n, k in ks:
            w, *_ = omegas(k, ck, cn, dt / n)
            r.append(np.abs(w / np.linalg.norm(k, axis=1)[:, None] - 1).ravel())
        r = np.concatenate(r)
        _, fK, fN, amax = omegas(G, ck, cn, dt)
        pen = [100 * np.clip(1 - fK, 0, None).ravel(), 100 * np.clip(0.05 - fN, 0, None).ravel(),
               [100 * max(amax ** 2 - CERT, 0)]]
        return np.concatenate([r ** (p / 2), *map(np.ravel, pen)])

    x = np.zeros(12) if x0 is None else x0
    for p in (2, 4, 8):
        x = least_squares(lambda c: res(c, p), x, max_nfev=4000).x
    ck, cn = x[:6], x[6:]
    errs = {}
    for n in MEDIA:
        k = ball(2 * np.pi * n * DX / LMIN, 40, 16, 16)
        w, *_ = omegas(k, ck, cn, dt / n)
        errs[n] = float(np.abs(w / np.linalg.norm(k, axis=1)[:, None] - 1).max())
    _, fK, fN, amax = omegas(bz_grid(33), ck, cn, dt)
    return x, errs, dict(fK_min=float(fK.min()), fN_min=float(fN.min()), certificate=float(amax ** 2))


if __name__ == "__main__":
    dts = [float(v) for v in sys.argv[1:]] or [0.42, 0.48, 0.54, 0.60, 0.68, 0.76, 0.85]
    out, x = {}, None
    for dt in dts:
        x, errs, cons = fit(dt, x)
        out[f"{dt:.2f}"] = dict(k0=x[:6].tolist(), n0=x[6:].tolist(), max_vp_err=errs, **cons)
        print(f"dt {dt:.2f}: max phase-velocity error air {errs[1.0]:.1e}, silica {errs[1.444]:.1e}, SiN {errs[2.0]:.1e};"
              f" fK_min {cons['fK_min']:.3f} fN_min {cons['fN_min']:.3f} certificate {cons['certificate']:.3f}", flush=True)
    json.dump(out, open("../paper/figdata/dt_scan.json", "w"), indent=1)
