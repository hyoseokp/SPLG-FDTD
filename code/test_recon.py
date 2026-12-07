"""Validation 7: Maxwell-constrained reconstruction of 20 nm fields from their 60 nm restriction.
Checks (i) the fine reference satisfies the frequency-domain operator used by the reconstruction (convention),
(ii) the reconstruction residual is round-off on interior edges, (iii) error vs bilinear interpolation."""
import sys

import numpy as np
import torch

import common as cm
import cuda_yee as cu
import hodge_build as hb
import recon as rc
import tfd_ref
import yee3d_torch as yt
from gen_testsets import canonical

dev = "cuda"

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "seed0"
    rho = cm.random_patterns(1, torch.Generator().manual_seed(0))["rho"] if which == "seed0" else canonical()[which]
    g = yt.Grid(20, 0.99 / np.sqrt(3))
    sim = yt.Simulation(g, dev, dtype=torch.float32)
    cy = cu.CudaYee(sim, None, None)
    Tp = yt.Hodge(hb.diagonal_subpixel(rho, 2).to(dev)).plane_tensors(g)
    k0, Kc = 51, 13                                               # coarse node planes z = -30 ... 750 nm
    (Ex, Ey, Ez), _ = cu.run_volume(cy, Tp, k0, k0 + 3 * Kc)
    sub = yt.Hodge(torch.zeros(1, 4, 4, g.n, g.n, device=dev), eps_layer_uniform=cm.EPS_SIO2, eps_air=cm.EPS_SIO2).plane_tensors(g)
    _, E_ref = cu.run_volume(cy, sub, k0, k0 + 1)
    e_ref = E_ref[0, :, 0].mean((-1, -2))                        # (F,)
    Ef = [a[:, 0].to(torch.complex128) / e_ref[:, None, None, None] for a in (Ex, Ey, Ez)]   # (F, planes, N, N)
    eps = torch.tensor(tfd_ref.eps_array(tfd_ref.ref_spec(20), g.n, maps=tfd_ref.layer_maps(rho, 20))).permute(3, 2, 1, 0)
    eps = [eps[c, k0:k0 + 3 * Kc + (1 if c < 2 else 0)].to(dev, torch.float64) for c in range(3)]
    w = 2 * np.pi * cm.frequencies_hz() * 20e-9 / cm.C0
    wt = 2 / g.courant * np.sin(w * g.courant / 2)
    R = rc.Reconstructor(wt, dev)
    truth = rc.fine_cubes(Ef, Kc).permute(1, 2, 3, 0, 4)          # (Kc, Y, X, F, nE)
    epsc = rc.fine_cubes(eps, Kc)                                 # (Kc, Y, X, nE)
    res_t = R.residual(truth, epsc)
    scale = (truth @ R.CtC.T).abs().amax()
    print(f"(i) fine reference interior residual / operator scale: {float(res_t.abs().max() / scale):.2e}")
    Ec = rc.restrict(Ef, Kc)
    corners = rc.coarse_corners(Ec).permute(1, 2, 3, 0, 4)        # (Kc, Y, X, F, 12)
    rec = R.solve(corners, epsc)
    lin = R.interpolate(corners)
    res_r = R.residual(rec, epsc)
    print(f"(ii) reconstruction interior residual / scale: {float(res_r.abs().max() / scale):.2e}")
    err = lambda a: float(((a - truth).abs() ** 2).sum().sqrt() / (truth.abs() ** 2).sum().sqrt())
    print(f"(iii) rel. L2 error over layer cells: Maxwell reconstruction {err(rec):.4f}, bilinear {err(lin):.4f}")
    I = R.I
    erri = lambda a: float(((a[..., I] - truth[..., I]).abs() ** 2).sum().sqrt() / (truth[..., I].abs() ** 2).sum().sqrt())
    print(f"     interior edges only: reconstruction {erri(rec):.4f}, bilinear {erri(lin):.4f}")
    pk = lambda a: float((a.abs() ** 2).amax())
    print(f"     peak |E|^2 (all lambda): truth {pk(truth):.3f}, reconstruction {pk(rec):.3f}, bilinear {pk(lin):.3f}")
