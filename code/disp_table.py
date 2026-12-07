"""Cells per wavelength that each class of Hodge operator needs for a given largest relative phase-velocity error (Supplementary Table of
the dispersion note): minimax fits by sequential linear programming over all directions in silicon nitride (n = 2, dt = 0.42 in vacuum units,
so dt = 0.21 in units of the medium), with positivity and stability imposed on the Brillouin zone and the error checked on a finer set of
wavevectors. Writes paper/figdata/disp_table.json. usage: python disp_table.py"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from disp_theory import ball, poly

DT = 0.21
TARGETS = (1e-2, 1e-3, 1e-4)
LADDER = (2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0, 130.0)
G = np.stack([a.ravel() for a in np.meshgrid(*[np.linspace(-np.pi, np.pi, 9)] * 3, indexing="ij")], 1)


def terms(s, degree):
    """Symmetric polynomial terms of a scalar filter of s_x, s_y, s_z up to the given degree."""
    e1, e2 = s.sum(1), (s ** 2).sum(1)
    t = [e1, e1 ** 2, e2]
    if degree >= 3:
        t += [e1 ** 3, e1 * e2, s.prod(1)]
    return np.stack(t, 1)


def filters(k, c, kind):
    """Edge and face filters (n, 3) of a class. kind: 2 or 3 scalar degree on the edges, 'K' component filters on the edges, 'KN' on both."""
    s = (2 * np.sin(k / 2)) ** 2
    sx, sy, sz = s[:, 0], s[:, 1], s[:, 2]
    comp = lambda v: np.stack([poly(v, sx, sy, sz), poly(v, sy, sz, sx), poly(v, sz, sx, sy)], 1)
    if kind in (2, 3):
        f = 1 + terms(s, kind) @ c
        return np.stack([f, f, f], 1), np.ones_like(s)
    return comp(c[:6]), (comp(c[6:]) if kind == "KN" else np.ones_like(s))


def lambdas(k, c, kind):
    """Two transverse eigenvalues of N^(1/2) C K C^T N^(1/2) on the lattice symbols, and the filters."""
    sg = 2 * np.sin(k / 2)
    fK, fN = filters(k, c, kind)
    pK, pN = np.maximum(fK, 1e-9), np.maximum(fN, 1e-9)
    x, y, z = sg[:, 0], sg[:, 1], sg[:, 2]
    C = np.zeros((len(k), 3, 3))
    C[:, 0, 1], C[:, 0, 2], C[:, 1, 0], C[:, 1, 2], C[:, 2, 0], C[:, 2, 1] = -z, y, z, -x, -y, x
    M = np.einsum("ni,nij,nj,nkj,nk->nik", np.sqrt(pN), C, pK, C, np.sqrt(pN))
    return np.linalg.eigvalsh(M)[:, 1:], fK, fN


def errors(k, c, kind):
    lam, *_ = lambdas(k, c, kind)
    w = 2 / DT * np.arcsin(np.clip(np.sqrt(np.clip(lam, 0, None)) * DT / 2, 0, 0.999999))
    return (w / np.linalg.norm(k, axis=1)[:, None] - 1).ravel()


def constraints(c, kind):
    lam, fK, fN = lambdas(G, c, kind)
    arg = np.sqrt(np.clip(lam.max(1), 0, None)) * DT / 2
    return np.concatenate([0.02 - fK.ravel(), 0.02 - fN.ravel(), arg - 0.98])


def jac(fun, c, h=1e-6):
    f0 = fun(c)
    J = np.zeros((len(f0), len(c)))
    for i in range(len(c)):
        d = np.zeros(len(c))
        d[i] = h
        J[:, i] = (fun(c + d) - f0) / h
    return f0, J


def fit(ppw, kind):
    """Sequential linear programming: minimize the largest error, trust region on the coefficients."""
    n = {2: 3, 3: 6, "K": 6, "KN": 12}[kind]
    k = ball(2 * np.pi / ppw, 12, 8, 8)
    res = lambda c: errors(k, c, kind)
    con = lambda c: constraints(c, kind)
    c, tr = np.zeros(n), 0.02
    best = np.abs(res(c)).max()
    for _ in range(40):
        r, J = jac(res, c)
        g, Gc = jac(con, c)
        sc = np.abs(r).max()
        A = np.block([[J / sc, -np.ones((len(r), 1))], [-J / sc, -np.ones((len(r), 1))], [Gc, np.zeros((len(g), 1))]])
        b = np.concatenate([-r / sc, r / sc, -g])
        lp = linprog(np.r_[np.zeros(n), 1.0], A_ub=A, b_ub=b, bounds=[(-tr, tr)] * n + [(0, None)], method="highs")
        if lp.status != 0:
            tr /= 2
            if tr < 1e-7:
                break
            continue
        trial = c + lp.x[:n]
        e = np.abs(res(trial)).max()
        if e < best and con(trial).max() < 1e-6:
            c, best, tr = trial, e, min(tr * 1.5, 0.2)
        else:
            tr /= 2
            if tr < 1e-7:
                break
    k2 = ball(2 * np.pi / ppw, 40, 16, 16)
    return float(np.abs(errors(k2, c, kind)).max())


out = {"dt_in_medium": DT, "targets": TARGETS, "ladder": LADDER, "errors": {}, "rows": {}}
for name, kind in (("Yee", None), ("scalar filter on edges, degree 2", 2), ("scalar filter on edges, degree 3", 3), ("component filters on edges", "K"), ("component filters on edges and faces", "KN")):
    if kind is None:
        err = [float(np.abs(errors(ball(2 * np.pi / p, 40, 16, 16), np.zeros(6), "K")).max()) for p in LADDER]
    else:
        err = [fit(p, kind) for p in LADDER]
    out["errors"][name] = err
    rows = []
    for t in TARGETS:
        hit = [p for p, e in zip(LADDER, err) if e <= t]
        rows.append(min(hit) if hit else None)
    out["rows"][name] = rows
    print(name, "smallest ladder value", rows, " errors", [f"{e:.1e}" for e in err], flush=True)
    json.dump(out, open(Path(__file__).resolve().parents[1] / "paper" / "figdata" / "disp_table.json", "w"), indent=1)
