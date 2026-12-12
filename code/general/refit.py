"""Fit a new dimensionless dielectric pair on CPU without changing paper files."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from fit_stencils import MARGIN, fit, err
from torchfdtd.hodge import GENERAL, Fit, phase_velocity


def refit(dx_nm, minimum_nm, courant, indices, min_ppw):
    """Use the original sequential LP and independently validate both polarizations."""
    indices = tuple(sorted(set(indices)))
    if (
        not indices
        or indices[0] != 1
        or not np.isfinite(indices).all()
        or not np.isfinite([dx_nm, minimum_nm, courant, min_ppw]).all()
        or min(dx_nm, minimum_nm, courant) <= 0
        or min_ppw <= 2
        or 3 * courant**2 >= MARGIN
    ):
        raise ValueError("Include vacuum, positive spacings, >2 cells per medium wavelength and 3 d² < 0.98")
    band = dict(vacuum_cells=minimum_nm / dx_nm, medium_cells=min_ppw)

    def residual(c):
        return np.concatenate([err(c, courant, n, **band) for n in indices])

    def quality(candidate):
        # Hold out directions, radii and intermediate indices. The error
        # estimate is sampled, whereas Fit.cfl bounds the whole zone.
        gen = np.random.default_rng(2718)
        dirs = gen.normal(size=(4096, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        radii = gen.uniform(0.01, 1, size=(len(dirs), 1))
        radii[:2048] = 1
        worst = 0.0
        for index in np.unique(np.r_[indices, np.linspace(1, max(indices), 17)]):
            kmax = 2 * np.pi / max(min_ppw, minimum_nm / (dx_nm * index))
            error = phase_velocity(kmax * dirs * radii, candidate, index) - 1
            worst = max(worst, float(np.abs(error).max()))
        return worst

    candidates = []
    split = 0.5 * np.log(MARGIN / (3 * courant**2))
    for seed in (np.zeros(12), np.array(GENERAL.k0 + GENERAL.n0)):
        c = fit(courant, np.r_[seed, split], residual=residual)
        try:
            candidate = Fit(tuple(c[:6]), tuple(c[6:12]), courant, max(indices), minimum_nm / dx_nm, min_ppw)
            candidate.cfl(1.001)
        except ValueError:
            continue
        candidates.append((quality(candidate), candidate))
    if not candidates:
        raise ValueError("No admissible candidate. Reduce the Courant number.")
    error, best = min(candidates, key=lambda item: item[0])
    return dict(
        dt=courant,
        k0=best.k0,
        n0=best.n0,
        calibration=asdict(best),
        dx_nm=dx_nm,
        minimum_wavelength_nm=minimum_nm,
        indices=indices,
        held_out_max_relative_phase_error=error,
        cfl_ratio=best.cfl(1.001),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dx-nm", type=float, required=True)
    p.add_argument("--minimum-nm", type=float, required=True)
    p.add_argument("--courant", type=float, required=True)
    p.add_argument("--indices", type=float, nargs="+", required=True)
    p.add_argument("--min-ppw", type=float, default=3.5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = refit(args.dx_nm, args.minimum_nm, args.courant, args.indices, args.min_ppw)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.output, result["held_out_max_relative_phase_error"], result["cfl_ratio"])
