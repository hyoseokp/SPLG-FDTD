"""Random dielectric devices for training and tests: voxel structures of tio2.random_tio2 (3D fields, multilayers, tapered
and slanted walls, lattices) with random indices, background and superstrate, and a random illumination.
Index sets: train (n_hi up to 3.0 without the gap 2.2 - 2.5), gap (2.2 - 2.5), si (3.48), high (3.0 - 3.6)."""
import math

import torch

import common as cm
import tio2

GAP_N = (2.2, 2.5)


def layers(eps):
    """The device layers (H / 20, n, n) of domain voxels (a view)."""
    b = -cm.Z_LO_NM // 20
    return eps[b:b + cm.LAYER_NM // 20]


def device(seed, kind="train"):
    """(eps (Z, n, n) voxels of the whole domain, illumination [(mx, my, phase, ax, ay)], meta)."""
    n, H = cm.PERIOD_NM // 20, cm.LAYER_NM
    rho, meta = tio2.random_tio2(seed, H, n)
    g = torch.Generator().manual_seed(int(seed) + 7_000_000)
    u = lambda: float(torch.rand((), generator=g))
    a = u()
    n_lo = 1.0 if a < 0.4 else cm.N_SIO2 if a < 0.8 else 1.0 + 0.9 * u()
    while True:
        lo = max(1.6, n_lo + 0.3)
        n_hi = {"train": lo + (3.0 - lo) * u(), "gap": GAP_N[0] + (GAP_N[1] - GAP_N[0]) * u(), "si": 3.48, "high": 3.0 + 0.6 * u()}[kind]
        if kind != "train" or not GAP_N[0] <= n_hi <= GAP_N[1]:
            break
    n_sup = n_lo if u() < 0.5 else 1.0
    below, above = -cm.Z_LO_NM // 20, (cm.Z_HI_NM - H) // 20
    e = n_lo ** 2 + rho * (n_hi ** 2 - n_lo ** 2)
    eps = torch.cat([torch.full((below, n, n), cm.EPS_SIO2), e, torch.full((above, n, n), n_sup ** 2)])
    pol = lambda: (lambda t: (math.cos(t), math.sin(t)))(2 * math.pi * u())
    waves = [(0, 0, 0.0, *pol())]
    if u() < 0.6:                                                          # add an oblique wave of a random lateral order
        while True:
            m = [int(7 * u()) - 3 for _ in range(2)]
            if 0 < m[0] ** 2 + m[1] ** 2 <= 10:
                break
        waves = [(0, 0, 0.0, *[0.5 * v for v in waves[0][3:]]), (*m, 2 * math.pi * u(), *pol())]
    meta.update(kind=kind, n_lo=n_lo, n_hi=n_hi, n_sup=n_sup, waves=waves)
    return eps, waves, meta
