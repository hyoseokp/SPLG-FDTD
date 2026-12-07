"""Validation 8: Schwarz reconstruction (wirebasket fixed, Ampere exact elsewhere) vs cell-only and bilinear."""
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
    sweeps = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rho = cm.random_patterns(1, torch.Generator().manual_seed(0))["rho"] if which == "seed0" else canonical()[which]
    g = yt.Grid(20, 0.99 / np.sqrt(3))
    sim = yt.Simulation(g, dev, dtype=torch.float32)
    cy = cu.CudaYee(sim, None, None)
    Tp = yt.Hodge(hb.diagonal_subpixel(rho, 2).to(dev)).plane_tensors(g)
    k0, Kc = 51, 13
    (Ex, Ey, Ez), _ = cu.run_volume(cy, Tp, k0, k0 + 3 * Kc)
    sub = yt.Hodge(torch.zeros(1, 4, 4, g.n, g.n, device=dev), eps_layer_uniform=cm.EPS_SIO2, eps_air=cm.EPS_SIO2).plane_tensors(g)
    _, E_ref = cu.run_volume(cy, sub, k0, k0 + 1)
    e_ref = E_ref[0, :, 0].mean((-1, -2))
    Ef = [a[:, 0].to(torch.complex128) / e_ref[:, None, None, None] for a in (Ex, Ey, Ez)]
    eps = torch.tensor(tfd_ref.eps_array(tfd_ref.ref_spec(20), g.n, maps=tfd_ref.layer_maps(rho, 20))).permute(3, 2, 1, 0)
    eps = [eps[c, k0:k0 + 3 * Kc + (1 if c < 2 else 0)].to(dev, torch.float64) for c in range(3)]
    w = 2 * np.pi * cm.frequencies_hz() * 20e-9 / cm.C0
    wt = 2 / g.courant * np.sin(w * g.courant / 2)
    S = rc.Schwarz(wt, eps, Kc, g.n, dev)
    truth = S.flatten(Ef)
    corners = rc.coarse_corners(rc.restrict(Ef, Kc)).permute(1, 2, 3, 0, 4)
    W = torch.as_tensor(rc.interp_matrix(), device=dev, dtype=torch.complex128)
    x0 = S.prior(corners, W)
    x1 = S.solve_type(x0, S.types[0])                      # level 1: cell interiors only
    x2 = S.run(x0, sweeps)
    err = lambda x: float((x - truth).norm() / truth.norm())
    print(f"rel. L2 error over the slab: bilinear {err(x0):.4f}, cells only {err(x1):.4f}, Schwarz ({sweeps} sweeps) {err(x2):.4f}")
    for name, x in (("truth", truth), ("Schwarz", x2)):
        rr = [S.residual(x, t).abs().max().item() for t in S.types]
        print(f"max Ampere residual on cell interiors / faces x, y, z ({name}): " + ", ".join(f"{v:.2e}" for v in rr))
    pk = lambda x: float((x.abs() ** 2).amax())
    print(f"peak |E|^2: truth {pk(truth):.3f}, bilinear {pk(x0):.3f}, cells {pk(x1):.3f}, Schwarz {pk(x2):.3f}")
    # save mid-layer |E|^2 maps (fine grid) at 540 nm for the figure
    li = cm.LAMBDAS_NM.index(540)
    def planes(x):
        Ex_, Ey_, Ez_ = S.unflatten(x)
        ks = (3 * 6, 3 * 6 + 1, 3 * 6 + 2)    # coarse node plane (z = 330 nm) and the two fine planes inside the cells
        return torch.stack([Ex_[li, k].abs() ** 2 + Ey_[li, k].abs() ** 2 for k in ks]).cpu().numpy()
    eps_mid = torch.stack([eps[0][k] for k in (3 * 6, 3 * 6 + 1, 3 * 6 + 2)]).cpu().numpy()
    np.savez(f"../paper/figdata/recon_{which}.npz", truth=planes(truth), bilinear=planes(x0), cells=planes(x1),
             schwarz=planes(x2), eps=eps_mid, err=np.array([err(x0), err(x1), err(x2)]),
             res_truth=np.array([S.residual(truth, t).abs().max().item() for t in S.types]),
             res_schwarz=np.array([S.residual(x2, t).abs().max().item() for t in S.types]))
    print("saved maps")
