"""Validation: a uniform dispersive TiO2 film (Siefke Sellmeier, discrete-time two-pole fit per grid) of thickness H on
silica, computed by the CUDA Yee solver with the explicit Lorentz poles at 20 and 10 nm and their Richardson
combination, against the Airy transmission with the Sellmeier index, over the dense spectrum of LH_LAMBDAS_NM.
usage: LH_LAMBDAS_NM=... python test_tio2_film.py [H_nm]"""
import json
import sys

import numpy as np
import torch

import tio2

H = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
CORR = "--stencils" in sys.argv                      # dispersion-optimized stencils of k0n0_fine_tio2.json
tio2.install(H, 60.0)
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev = "cuda"


def airy(lam):
    k0 = 2 * np.pi / lam
    n1, n2, n3 = cm.N_SIO2, tio2.n_sellmeier(lam), 1.0
    t12, t23 = 2 * n1 / (n1 + n2), 2 * n2 / (n2 + n3)
    r21, r23 = (n2 - n1) / (n1 + n2), (n2 - n3) / (n2 + n3)
    dl = n2 * k0 * H
    t = t12 * t23 * np.exp(1j * dl) / (1 - r21 * r23 * np.exp(2j * dl))
    return t * np.exp(1j * k0 * ((cm.MON_Z_NM - H) - n1 * cm.MON_Z_NM))


def film(dx, rho_full):
    fit = json.load(open("k0n0_fine_tio2.json")).get(str(dx)) if CORR else None
    g = yt.Grid(dx, fit["dt"] if fit else 0.99 / np.sqrt(3), n_lat=rho_full.shape[-1] * 20 // dx)
    sim = yt.Simulation(g, dev)
    cy = cu.CudaYee(sim, fit["k0"] if fit else None, fit["n0"] if fit else None)
    ei, coef, _ = tio2.fit_poles(dx, g.courant)
    cy.set_poles(coef, fit.get("m") if fit else None)
    out = []
    for r in (rho_full, torch.zeros_like(rho_full)):
        eps, W = tio2.reference_edges(r, dx, H, ei)
        if r is not rho_full:                                       # all-silica reference
            eps = [torch.full_like(e, cm.EPS_SIO2) for e in eps]
        T3 = tio2.octants_diag(*[1 / e for e in eps])[None].to(dev)
        E = cu.run(cy, T3, W=[w[None].to(dev) for w in W])
        out.append(E[0, :, 0].mean((-1, -2)).cpu().numpy())
    return out[0] / out[1]


if __name__ == "__main__":
    lam = np.array(cm.LAMBDAS_NM, dtype=float)
    rho = torch.ones(H // 20, 4, 4)                                 # 80 nm laterally (uniform film)
    t20 = film(20, rho)
    t10 = film(10, rho) if (not CORR or "10" in json.load(open("k0n0_fine_tio2.json"))) else t20
    ta = airy(lam)
    tr = (4 * t10 - t20) / 3
    res = {}
    for name, t in (("Yee 20 nm", t20), ("Yee 10 nm", t10), ("Richardson", tr)):
        ph = np.degrees(np.angle(t / ta))
        er = np.abs(t / ta - 1)
        res[name] = dict(phase_deg=ph.round(3).tolist(), rel=er.round(5).tolist())
        print(f"{name:>11}: max |phase| {np.abs(ph).max():6.2f} deg (at {lam[np.abs(ph).argmax()]:.0f} nm), max rel {er.max():.4f},"
              f" mean rel {er.mean():.4f}")
    json.dump(dict(H_nm=H, lambdas=lam.tolist(), stencils=CORR, **res),
              open(f"../paper/figdata/tio2_film_H{H}{'_stencils' if CORR else ''}.json", "w"), indent=1)
