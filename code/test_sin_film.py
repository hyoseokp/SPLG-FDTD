"""Validation of the SiN reference grids against the exact transfer matrix: planar films in the 3840 nm layout (SiO2
substrate, the stack, 600 nm SiO2 cladding, air), x-polarized normal incidence, zero-order transmission at the exit
monitor normalized by the all-silica run (as gen_data_sin), over the same time window as the data (130 fs).
Cases: a 3840 nm SiN slab, and 4 x 960 nm layers SiN / SiO2 / SiN / SiO2. Grids: plain Yee (Courant 0.99 / sqrt 3)
and the dispersion-optimized stencils of k0n0_fine_sin.json (with M), each at 20 and 10 nm, and their Richardson
combinations (4 t10 - t20) / 3. The transfer matrix uses the Luke 2015 Sellmeier index (the target of the pole fits).
usage: LH_LAMBDAS_NM=420,540,670 python test_sin_film.py"""
import json
import os
from pathlib import Path

os.environ.setdefault("LH_LAMBDAS_NM", "420,540,670")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import sin  # noqa: E402
sin.install(3840, 130.0, 600)
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev = "cuda"
FINE = json.load(open(Path(__file__).with_name("k0n0_fine_sin.json")))


def tmm(lam, layers):
    """Exit-monitor field per unit incident field, divided by the all-silica propagation (normal incidence)."""
    k0 = 2 * np.pi / lam
    ns, na = cm.N_SIO2, 1.0
    E, G = 1.0 + 0j, na + 0j                                        # air side of the top interface, unit field
    for n, d in reversed(layers):                                   # (E, dE/dz / (i k0)) down to z = 0
        c, s = np.cos(k0 * n * d), np.sin(k0 * n * d)
        E, G = c * E - 1j * s * G / n, c * G - 1j * n * s * E
    a_inc = (E + G / ns) / 2
    top = sum(d for _, d in layers)
    return np.exp(1j * k0 * (cm.MON_Z_NM - top)) / a_inc / np.exp(1j * ns * k0 * cm.MON_Z_NM)


def fdtd(rho, dx, corrected):
    fit = FINE[str(dx)] if corrected else None
    g = yt.Grid(dx, fit["dt"] if fit else 0.99 / np.sqrt(3), n_lat=rho.shape[-1] * 20 // dx)
    cy = cu.CudaYee(yt.Simulation(g, dev), fit["k0"] if fit else None, fit["n0"] if fit else None)
    ei, coef, _ = sin.fit_poles(dx, g.courant)
    cy.set_poles(coef, fit["m"] if fit else None)
    k0, k1 = g.spec["k_slab"]
    out = []
    with torch.no_grad():
        for r, silica in ((rho, False), (torch.zeros_like(rho), True)):
            eps, W = sin.reference_edges(r.to(dev), dx, ei)
            inv = [torch.full_like(e, 1 / cm.EPS_SIO2) if silica else 1 / e for e in eps]
            E = cu.run_edges(cy, *[x[None] for x in inv], W=[w[None] for w in W], active=(k0 - 3, k1 + 3))
            out.append(E[0, :, 0].mean((-1, -2)).cpu().numpy())
    return out[0] / out[1]


if __name__ == "__main__":
    lam = np.array(cm.LAMBDAS_NM, dtype=float)
    nsin = sin.n_sin(lam)
    cases = {"slab 3840": ([1.0] * 4, [(nsin, 3840)]),
             "4x960 SiN/SiO2": ([1.0, 0.0, 1.0, 0.0], [(nsin, 960), (cm.N_SIO2, 960)] * 2)}
    res = {}
    for name, (rl, layers) in cases.items():
        rho = torch.cat([torch.full((960 // 20, 4, 4), v) for v in rl])
        t_ex = tmm(lam, layers + [(cm.N_SIO2, sin.CLAD_NM)])
        t = {}
        for corr in (False, True):
            tag = "corrected" if corr else "plain"
            t20, t10 = fdtd(rho, 20, corr), fdtd(rho, 10, corr)
            t[f"{tag} 20 nm"], t[f"{tag} 10 nm"], t[f"{tag} Richardson"] = t20, t10, (4 * t10 - t20) / 3
        print(f"\n{name}: |t_TMM| {np.abs(t_ex).round(4)} at {lam} nm")
        res[name] = {}
        for k, v in t.items():
            ph = np.degrees(np.angle(v / t_ex))
            am = np.abs(v) / np.abs(t_ex) - 1
            rel = np.abs(v / t_ex - 1)
            res[name][k] = dict(phase_deg=ph.round(3).tolist(), amp_rel=am.round(5).tolist(), rel=rel.round(5).tolist())
            print(f"  {k:>21}: phase err (deg) {np.round(ph, 2)}  amplitude err {np.round(am, 4)}  |t/t_TMM - 1| {np.round(rel, 4)}")
    json.dump(dict(lambdas=lam.tolist(), T_fs=130, results=res), open(Path(__file__).parent.parent / "tmp" / "sin" / "film_tmm.json", "w"),
              indent=1)
