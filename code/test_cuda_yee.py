"""Validation 6: fused CUDA solver vs the torch reference (forward), and its hand-written adjoint vs torch
autograd (gradient w.r.t. the plane tensors), in double precision on a small grid with a short random drive."""
import json

import numpy as np
import torch

import common as cm
import cuda_yee as cu
import hodge_build as hb
import yee3d_torch as yt

dev, dt64 = "cuda", torch.float64
FIT = json.load(open("k0n0_fit.json"))["0.42"]

if __name__ == "__main__":
    torch.manual_seed(0)
    g = yt.Grid(60, 0.42, n_lat=6)
    g.steps = 70
    sim = yt.Simulation(g, dev, dtype=dt64, chunk=16)
    sim.wave = torch.randn(g.steps, device=dev, dtype=dt64)
    rho = torch.rand(2, 36, 36, generator=torch.Generator().manual_seed(1))
    T_layer = hb.full_subpixel(rho, 6).to(dev, dt64)
    T_layer = torch.stack([T_layer * s for s in (0.9, 1.0, 0.95)], 1)        # distinct bottom/interior/top sets
    k0, n0 = torch.tensor(FIT["k0"], device=dev, dtype=dt64), torch.tensor(FIT["n0"], device=dev, dtype=dt64)
    # put the monitor inside the short-run light cone: monitor plane next to the source
    g.spec = dict(g.spec, k_mon=g.spec["k_src"] + 2)
    T = yt.Hodge(T_layer, k0=k0, n0=n0).plane_tensors(g).detach().requires_grad_(True)

    class _H(yt.Hodge):
        def plane_tensors(self, grid):
            return T
    E_t = sim.run(_H(T_layer, k0=k0, n0=n0), check_cfl=False)
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"], chunk=16)
    cy.wave = sim.wave.cpu().numpy()
    E_c = cu.run(cy, T)
    print("forward max |E_c - E_t| / max|E_t| :", float((E_c - E_t).abs().max() / E_t.abs().max()))
    W = torch.randn_like(E_t.real) + 1j * torch.randn_like(E_t.real)
    lt = (W * E_t).real.sum()
    gt, = torch.autograd.grad(lt, T)
    lc = (W * E_c).real.sum()
    gc, = torch.autograd.grad(lc, T)
    rel = float((gc - gt).norm() / gt.norm())
    print("adjoint  |dL/dT_cuda - dL/dT_autograd| / |dL/dT_autograd| :", rel)
    print("grad norm", float(gt.norm()))
