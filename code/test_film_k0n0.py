"""Validation 4: uniform film on the 60 nm grid with the dispersion-optimized Hodges K0, N0 (analytic fit),
against the Airy formula; Yee 60 nm and Yee 20 nm for comparison."""
import json

import numpy as np
import torch

import common as cm
import yee3d_torch as yt
from test_thinfilm import airy_t

dev = "cuda"
FIT = json.load(open("k0n0_fit.json"))


def film_t(dx, courant, k0=None, n0=None):
    g = yt.Grid(dx, courant, n_lat=4)
    sim = yt.Simulation(g, dev)
    T = torch.zeros(1, 4, 4, 4, 4, device=dev)
    kw = dict(k0=None if k0 is None else torch.tensor(k0, device=dev),
              n0=None if n0 is None else torch.tensor(n0, device=dev))
    with torch.no_grad():
        e = sim.run(yt.Hodge(T, eps_layer_uniform=cm.EPS_SIN, **kw))[0, :, 0].mean((-1, -2)).cpu().numpy()
        r = sim.run(yt.Hodge(T, eps_layer_uniform=cm.EPS_SIO2, eps_air=cm.EPS_SIO2, **kw))[0, :, 0].mean((-1, -2)).cpu().numpy()
    return e / r


if __name__ == "__main__":
    lam = np.array(cm.LAMBDAS_NM)
    ta = airy_t(lam)
    rows = [("Yee 20 nm", film_t(20, 0.99 / np.sqrt(3))), ("Yee 60 nm", film_t(60, 0.42))]
    for dt in ("0.42", "0.36"):
        rows.append((f"K0N0 60 nm dt {dt}", film_t(60, float(dt), FIT[dt]["k0"], FIT[dt]["n0"])))
    print("lambda nm           ", lam)
    for name, t in rows:
        print(f"{name:>20} phase err deg {np.round(np.degrees(np.angle(t / ta)), 2)}  |t/t_a - 1| max {np.abs(t / ta - 1).max():.4f}")
