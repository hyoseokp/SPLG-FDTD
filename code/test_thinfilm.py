"""Validation 1: uniform SiN film on SiO2, normal incidence. Compare the normalized exit-plane transmission
with the analytic Airy formula on the 20 and 60 nm grids (staircase = exact here, no lateral structure)."""
import sys

import numpy as np
import torch

import common as cm
import yee3d_torch as yt

dev = "cuda"


def airy_t(lam_nm):
    k0 = 2 * np.pi / lam_nm
    n1, n2, n3, d = cm.N_SIO2, cm.N_SIN, 1.0, cm.LAYER_NM
    t12, t23 = 2 * n1 / (n1 + n2), 2 * n2 / (n2 + n3)
    r21, r23 = (n2 - n1) / (n1 + n2), (n2 - n3) / (n2 + n3)
    dl = n2 * k0 * d
    t = t12 * t23 * np.exp(1j * dl) / (1 - r21 * r23 * np.exp(2j * dl))
    # field at the monitor relative to the all-substrate reference at the same plane
    return t * np.exp(1j * k0 * ((cm.MON_Z_NM - d) - n1 * cm.MON_Z_NM))


def run(dx, courant):
    g = yt.Grid(dx, courant, n_lat=4)
    sim = yt.Simulation(g, dev)
    T = torch.zeros(1, 4, 4, 4, 4, device=dev)
    film = yt.Hodge(T, eps_layer_uniform=cm.EPS_SIN)
    ref = yt.Hodge(T, eps_layer_uniform=cm.EPS_SIO2, eps_air=cm.EPS_SIO2)
    with torch.no_grad():
        e = sim.run(film)[0, :, 0].mean((-1, -2)).cpu().numpy()
        r = sim.run(ref)[0, :, 0].mean((-1, -2)).cpu().numpy()
    return e / r, g


if __name__ == "__main__":
    lam = np.array(cm.LAMBDAS_NM)
    ta = airy_t(lam)
    for dx, cour in ((20, 0.99 / np.sqrt(3)), (60, 0.42)):
        t, g = run(dx, cour)
        err = np.abs(t - ta) / np.abs(ta)
        print(f"dx {dx} nm, {g.steps} steps: |t| sim {np.round(np.abs(t), 4)}")
        print(f"   analytic |t| {np.round(np.abs(ta), 4)}")
        print(f"   phase err deg {np.round(np.degrees(np.angle(t / ta)), 2)}  rel err max {err.max():.4f}")
    sys.stdout.flush()
