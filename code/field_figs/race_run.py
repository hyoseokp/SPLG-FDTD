"""Pulse race through a long laterally uniform SiN slab (quasi-1D column: normal incidence, small periodic cell).
The paper's solvers unchanged: learned 60 nm (classical octant tensors of sin.coarse_classical_fast, closure
runs_pod/closure_sin/closure.pt applied by train_sin.apply_closure, k0n0_coarse_sin.json stencils, explicit poles),
classical 60 nm (the same without closure), optionally plain Yee 60 nm (k0 = n0 = m = 0), and the corrected 20 / 10 nm
grids (k0n0_fine_sin.json, sin.reference_edges). The slab is the training layout (sin.install) with a taller stack:
silica substrate, SiN [0, H], 600 nm silica cladding, air; the closure sees and corrects the planes of the stack plus
the same margins as in training (train_sin NET0 / OUT0 follow H).
Per grid the plane-mean Ex is Fourier transformed on the fly at the frequencies of LH_LAMBDAS_NM (a dense comb around
the pulse bands) and divided by the plane-mean Ex of an all-silica run of the same grid at z0 = -360 nm (the incident
field there): H(z, f) is the transfer from the incident field at z0 to every node plane, on the grid's own nodes.
usage: LH_SIN_H=30720 LH_SIN_T_FS=320 LH_PERIOD_NM=480 LH_LAMBDAS_NM=... python race_run.py --grids 60,20,10 --tag X"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE, ROOT = HERE.parent, HERE.parents[1]
sys.path.insert(0, str(CODE))

ap = argparse.ArgumentParser()
ap.add_argument("--grids", default="60,20,10")
ap.add_argument("--plain", action="store_true", help="also plain Yee 60 nm (k0 = n0 = m = 0)")
ap.add_argument("--closure", default=str(ROOT / "runs_pod" / "closure_sin" / "closure.pt"))
ap.add_argument("--tag", default="")
ap.add_argument("--line", type=int, default=0, help="0: uniform SiN slab; else SiN lines of this width (nm, multiple of 20) "
                "along y, one per lateral period (period LH_PERIOD_NM), SiO2 gap fill: a grating extruded through H")
ap.add_argument("--line-dir", default="y", choices=("y", "x"), help="lines along y (pattern varies in x, E across the lines) or x")
ap.add_argument("--out", default=str(ROOT / "runs" / "field_figs" / "race"))
a = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_sin as ts  # noqa: E402  (sin.install with LH_SIN_H / LH_SIN_T_FS)
import sin  # noqa: E402
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev = "cuda"
Z0_NM = -360


def loop(cy, g, S, OD, W, active):
    """Forward run; returns the DFT of the plane-mean Ex (B, F, P) complex (sum E e^{+i w t} dt)."""
    cy.active = None if active is None else (max(int(active[0]), 0), min(int(active[1]), g.nz))
    B = S[0].shape[0]
    st, buf = cy.new_state(B), cy.buffers(B)
    F = cy.dft.shape[1]
    acc = torch.zeros((B, F, 2, 2, cy.ny, cy.nx), device=dev, dtype=cy.dtype)
    zr = torch.zeros((2, F, B, g.nz + 1), device=dev, dtype=cy.dtype)
    for n in range(g.steps):
        cy.step(st, n, S, None, "x", acc, buf, OD=OD, W=W)
        em = st["Ex"].mean((-1, -2))                                       # (B, P)
        w = cy.dft[n]                                                       # (F, 2)
        zr[0].add_(w[:, 0, None, None] * em[None])
        zr[1].add_(w[:, 1, None, None] * em[None])
    return torch.complex(zr[0], zr[1]).permute(1, 0, 2).cpu().numpy()


def silica(cy, g, coarse):
    P, n = g.nz + 1, g.n
    s = (1 / cm.EPS_SIO2) ** 0.5
    S = [torch.full((1, p, n, n), s, device=dev) for p in (P, P, P - 1)]
    W = [torch.zeros((1, p, n, n), device=dev) for p in (P, P, P - 1)]
    OD = torch.zeros((1, P, 12, n, n), device=dev) if coarse else None
    return loop(cy, g, S, OD, W, None)[0]


def k_of(g, z_nm):
    return int(round((z_nm - cm.Z_LO_NM) / g.dx_nm))


def main():
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    H = sin.H_NM
    n_vox = cm.PERIOD_NM // 20
    rho = torch.ones((1, H // 20, n_vox, n_vox), device=dev)               # uniform SiN slab
    if a.line:
        nl = a.line // 20
        i0 = (n_vox - nl) // 2
        prof = torch.zeros(n_vox, device=dev)
        prof[i0:i0 + nl] = 1.0
        rho = rho * (prof[None, :] if a.line_dir == "y" else prof[:, None])   # (ny, nx): lines along y vary in x
    info = dict(H_nm=H, period_nm=cm.PERIOD_NM, line_nm=a.line, line_dir=a.line_dir, T_fs=cm.T_PHYS_S * 1e15, lambdas_nm=list(cm.LAMBDAS_NM), grids={})
    for dx in [int(v) for v in a.grids.split(",")]:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        if dx == 60:
            co = ts.Coarse(dev)
            g, cy = co.grid, co.cy
            net = ts.ClosureSiN(64, 4).to(dev).eval()
            net.load_state_dict(torch.load(a.closure, map_location=dev))
            with torch.no_grad():
                T, Wc = co.classical(rho)
                Tn, Wn = ts.apply_closure(net, rho, T, Wc, co.eps_inf)
                T2 = torch.cat([Tn, T], 0)
                W2 = [torch.cat([x, y], 0).contiguous() for x, y in zip(Wn, Wc)]
                Sx, Sy, Sz, _, OD = cu.plane_inputs(T2)
                S = [x.contiguous() for x in (Sx, Sy, Sz)]
                Hz = loop(cy, g, S, OD.contiguous(), W2, None)
                e0 = silica(cy, g, True)
            res = {"learned60": Hz[0], "classical60": Hz[1]}
            names = ["learned60", "classical60"]
            if a.plain:
                fit = co.fit
                sim = yt.Simulation(g, dev)
                cyp = cu.CudaYee(sim, [0.0] * len(fit["k0"]), [0.0] * len(fit["n0"]))
                cyp.set_poles(sin.fit_poles(60, fit["dt"])[1], [0.0] * len(fit["m"]))
                with torch.no_grad():
                    Sx, Sy, Sz, _, OD = cu.plane_inputs(T)
                    res["plain60"] = loop(cyp, g, [x.contiguous() for x in (Sx, Sy, Sz)], OD.contiguous(),
                                          [w.contiguous() for w in Wc], None)[0]
                    e0p = silica(cyp, g, True)
                names.append("plain60")
        else:
            fit = json.load(open(CODE / "k0n0_fine_sin.json"))[str(dx)]
            g = yt.Grid(dx, fit["dt"])
            cy = cu.CudaYee(yt.Simulation(g, dev), fit["k0"], fit["n0"])
            ei, coef, _ = sin.fit_poles(dx, fit["dt"])
            cy.set_poles(coef, fit["m"])
            with torch.no_grad():
                eps, Wf = sin.reference_edges(rho[0], dx, ei)
                S = [(1 / e)[None].sqrt().contiguous() for e in eps]
                W = [w[None].contiguous() for w in Wf]
                k0, k1 = g.spec["k_slab"]
                Hz = loop(cy, g, S, None, W, (k0 - 3, k1 + 3))
                e0 = silica(cy, g, False)
            res = {f"yee{dx}": Hz[0]}
            names = [f"yee{dx}"]
        k0 = k_of(g, Z0_NM)
        rec = {}
        for nm in names:
            ref = e0p if nm == "plain60" else e0
            rec[f"H_{nm}"] = (res[nm] / ref[:, k0:k0 + 1]).astype(np.complex64)
        rec.update(z_nodes=g.spec["z_nodes"], k_slab=np.array(g.spec["k_slab"]), dt_fs=g.dt_s * 1e15, steps=g.steps)
        np.savez_compressed(out / f"race_dx{dx}{a.tag}.npz", **rec)
        info["grids"][dx] = dict(names=names, seconds=time.time() - t0, steps=g.steps, nz=g.nz, n_lat=g.n,
                                 peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        print(json.dumps(info["grids"][dx]), flush=True)
        torch.cuda.empty_cache()
    json.dump(info, open(out / f"race_run{a.tag}_info.json", "w"), indent=1)


if __name__ == "__main__":
    main()
