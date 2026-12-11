"""Common footing of the per-grid stack outputs of stack_fields.py for the harmonic figure and the movies: amplitude
scale per grid (time-domain frames: fit of the all-silica source trace to the 10 nm one; harmonic fields are already
normalized by the incident exit field of each grid), x band limit / resampling of x-z slices (movie_util.resample_x),
z planes shared by the grids, Richardson reference (4 E10 - E20) / 3."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

import movie_util as mu

Z_LO, H_STACK, TOP, MON = -1080, 3840, 4440, 4920
WIN = (-600, 5040)
GRIDS = (60, 20, 10)


class Stack:
    def __init__(self, d: Path, seed: int, tag=""):
        self.G = {dx: np.load(d / f"stack_s{seed}_dx{dx}{tag}.npz") for dx in GRIDS}
        self.seed = seed
        self.family = str(self.G[60]["family"])
        tr = {}
        for dx in GRIDS:
            v = self.G[dx]["trace"].astype(np.float64)
            tr[dx] = ((np.arange(len(v)) + 1) * float(self.G[dx]["trace_dt_fs"]), v)
        cs = CubicSpline(*tr[10])
        peak = float(np.abs(tr[10][1]).max())
        self.scale = {}
        for dx in GRIDS:
            t, v = tr[dx]
            m = t <= tr[10][0][-1]
            r = cs(t[m])
            self.scale[dx] = float((v[m] * r).sum() / (r * r).sum()) * peak
        self.z = {dx: self.G[dx]["z_nodes"] for dx in GRIDS}

    def planes(self, dx, step):
        z = self.z[dx]
        k = np.flatnonzero((z - Z_LO) % step == 0)
        return k, z[k]

    def on(self, arr, dx, n_out, step, real=True):
        """Slice (..., P, N) of grid dx on the z planes of spacing step and the x positions of n_out cells."""
        k, _ = self.planes(dx, step)
        return mu.resample_x(arr[..., k, :], n_out, real=real)

    def set(self, get, n_out, step, real=True):
        """dict name -> slice on (step, n_out) for learned60, classical60, yee20, yee10 and the Richardson 'ref';
        get(dx, name) returns the raw (..., P, N) slice of a grid."""
        out = {"learned60": self.on(get(60, "learned60"), 60, n_out, step, real) if step % 60 == 0 else None,
               "classical60": self.on(get(60, "classical60"), 60, n_out, step, real) if step % 60 == 0 else None,
               "yee20": self.on(get(20, "yee20"), 20, n_out, step, real),
               "yee10": self.on(get(10, "yee10"), 10, n_out, step, real)}
        out["ref"] = (4 * out["yee10"] - out["yee20"]) / 3
        return out
