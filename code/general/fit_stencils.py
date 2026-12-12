"""Stencils K0, N0 of the 60 nm grid for media n = 1 ... 3.5 at once: minimax phase-velocity error over all directions, for at least
MIN_PPW cells per wavelength and wavelengths above 410 nm (sequential linear programming as in disp_table.py).
usage: python fit_stencils.py DT ...    writes k0n0_60_DT.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from solver import CODE, MIN_PPW
from disp_theory import ball, omegas

MARGIN = 0.98
NS = (1.0, 1.2, 1.444, 1.75, 2.0, 2.5, 3.0, 3.5)
G = np.stack([a.ravel() for a in np.meshgrid(*[np.linspace(0, np.pi, 9)] * 3, indexing="ij")], 1)


def err(c, dt, n, fine=False, *, vacuum_cells=410/60, medium_cells=MIN_PPW):
    k = ball(2 * np.pi / max(medium_cells, vacuum_cells / n), *((24, 12, 12) if fine else (8, 7, 7)))
    return (omegas(k, c[:6], c[6:12], dt / n)[0] / np.linalg.norm(k, axis=1)[:, None] - 1).ravel()


def con(c, dt):
    """Sufficient conditions for every correction of the network (octant tensors with eigenvalues in (0, 1]):
    fK >= 1, so K = K_loc + S (K0 - 1) S >= K_loc > 0; fN > 0; and 3 dt^2 max fK max fN <= MARGIN, so that
    dt^2 lambda_max(N0 C K C^T) / 4 < 1 (|C|^2 <= 12, K <= max fK). c[12] splits the product into two bounds."""
    _, fK, fN, _ = omegas(G, c[:6], c[6:12], 1e-6)
    lK, lN = np.log(np.maximum(fK, 1e-3)).ravel(), np.log(np.maximum(fN, 1e-3)).ravel()
    return np.concatenate([1 - fK.ravel(), 0.05 - fN.ravel(), lK - c[12], lN + c[12] - np.log(MARGIN / (3 * dt ** 2))])


def certificate(c, dt):
    g = np.linspace(0, np.pi, 41)
    _, fK, fN, _ = omegas(np.stack([a.ravel() for a in np.meshgrid(g, g, g, indexing="ij")], 1), c[:6], c[6:12], 1e-6)
    return dict(fK_min=float(fK.min()), fN_min=float(fN.min()), bound=float(3 * dt ** 2 * fK.max() * fN.max()))


def jac(f, c, h=1e-6):
    f0 = f(c)
    return f0, np.stack([(f(c + h * e) - f0) / h for e in np.eye(len(c))], 1)


def fit(dt, c, *, residual=None):
    res = residual or (lambda c: np.concatenate([err(c, dt, n) for n in NS]))
    tr, best = 0.02, np.inf if con(c, dt).max() > 1e-6 else np.abs(res(c)).max()
    for _ in range(60):
        (r, J), (g, Gc) = jac(res, c), jac(lambda v: con(v, dt), c)
        s = np.abs(r).max()
        A = np.block([[J / s, -np.ones((len(r), 1))], [-J / s, -np.ones((len(r), 1))], [Gc, np.zeros((len(g), 1))]])
        lp = linprog(np.r_[np.zeros(13), 1.0], A_ub=A, b_ub=np.r_[-r / s, r / s, -g], bounds=[(-tr, tr)] * 13 + [(0, None)], method="highs")
        t = c + lp.x[:13] if lp.status == 0 else c
        e = np.abs(res(t)).max()
        if lp.status == 0 and e < best * (1 - 1e-5) and con(t, dt).max() < 1e-5:
            c, best, tr = t, e, min(1.5 * tr, 0.2)
        else:
            tr /= 2
        if tr < 1e-6:
            break
    return c


if __name__ == "__main__":
    old = json.load(open(CODE / "k0n0_coarse_sin.json"))["60"]
    c0 = np.r_[old["k0"], old["n0"]]
    show = lambda c, dt: {n: round(float(np.abs(err(c, dt, n, True)).max()), 5) for n in NS}
    print("SiN stencils, dt", old["dt"], show(c0, old["dt"]), certificate(c0, old["dt"]))
    for dt in map(float, sys.argv[1:]):
        c = min((fit(dt, np.r_[s, 0.5 * np.log(MARGIN / (3 * dt ** 2))]) for s in (np.zeros(12), 0.5 * c0, c0)), key=lambda v: max(show(v, dt).values()))
        print("dt", dt, show(c, dt), certificate(c, dt), flush=True)
        json.dump(dict(dt=dt, k0=list(c[:6]), n0=list(c[6:12]), error=show(c, dt), **certificate(c, dt)), open(Path(__file__).with_name(f"k0n0_60_{dt}.json"), "w"), indent=1)
