"""Validation of the Lorentz poles (explicit leapfrog ADE) in the fused CUDA solver, double precision, short random
drive, octant tensors: (1) forward and adjoint against autograd of the torch reference, gradients with respect to the
octant tensors and the per-edge pole weights; (2) reverse reconstruction with poles against checkpoints."""
import json

import torch

import common as cm
import cuda_yee as cu
import yee3d_torch as yt
from test_cuda_octant import random_octants, grad_of

dev, dt64 = "cuda", torch.float64
FIT = json.load(open("k0n0_fit.json"))["0.42"]
COEF = [(0.9, 0.35), (2.5, 0.8)]                    # (S, w0^2) in grid units, w0 dt < 2
MCOEF = json.load(open("k0n0_fine_tio2.json"))["20"]["m"] if "--m" in __import__("sys").argv else None


def weights(P, N, gen, lo, hi):
    """Random pole weights in [0, 1] on node planes lo..hi (Ex, Ey) and half planes lo..hi-1 (Ez)."""
    W = []
    for planes in (P, P, P - 1):
        w = torch.zeros(2, planes, N, N, dtype=dt64)
        w[:, lo:hi + (1 if planes == P else 0)] = torch.rand(2, hi - lo + (1 if planes == P else 0), N, N, generator=gen, dtype=dt64)
        W.append(w.to(dev))
    return W


if __name__ == "__main__":
    gen = torch.Generator().manual_seed(3)
    g = yt.Grid(60, 0.42, n_lat=6)
    g.steps = 70
    sim = yt.Simulation(g, dev, dtype=dt64, chunk=16)
    sim.wave = torch.randn(g.steps, generator=gen, dtype=dt64).to(dev)
    g.spec = dict(g.spec, k_mon=g.spec["k_src"] + 2)
    k0, n0 = torch.tensor(FIT["k0"], device=dev, dtype=dt64), torch.tensor(FIT["n0"], device=dev, dtype=dt64)
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"], chunk=16)
    cy.wave = sim.wave.cpu().numpy()
    cy.set_poles(COEF, MCOEF)
    P = g.nz + 1
    T3 = random_octants(2, P, g.n, gen)
    W = weights(P, g.n, gen, g.spec["k_src"] - 1, g.spec["k_src"] + 6)
    Wd = (torch.randn(2, len(cm.LAMBDAS_NM), 2, g.n, g.n, generator=gen, dtype=dt64)
          + 1j * torch.randn(2, len(cm.LAMBDAS_NM), 2, g.n, g.n, generator=gen, dtype=dt64)).to(dev)

    class _H(yt.Hodge):
        def __init__(self, T):
            super().__init__(T[:, 0, :4, :4], k0=k0, n0=n0)
            self.T = T

        def plane_tensors(self, grid):
            return self.T

    def both(fn):
        Tg = T3.detach().clone().requires_grad_(True)
        Wg = [w.detach().clone().requires_grad_(True) for w in W]
        E = fn(Tg, Wg)
        gr = torch.autograd.grad((Wd * E).real.sum(), [Tg, *Wg])
        return E.detach(), gr

    mt_ = None if MCOEF is None else torch.tensor(MCOEF, device=dev, dtype=dt64)
    Et, gt = both(lambda T, Wg: sim.run(_H(T), check_cfl=False, ade=dict(coef=COEF, W=Wg, m=mt_)))
    Ec, gc = both(lambda T, Wg: cu.run(cy, T, W=Wg))
    rel = lambda a, b: float((a - b).norm() / b.norm())
    print("(1) poles forward CUDA vs torch :", float((Ec - Et).abs().max() / Et.abs().max()))
    print("    gradient octant tensors     :", rel(gc[0], gt[0]))
    print("    gradient pole weights x,y,z :", [rel(a, b) for a, b in zip(gc[1:], gt[1:])])
    # effect of the poles at all (sanity): forward without them
    cy0 = cu.CudaYee(sim, FIT["k0"], FIT["n0"], chunk=16)
    cy0.wave = cy.wave
    with torch.no_grad():
        E0 = cu.run(cy0, T3)
    print("    relative change of the exit field by the poles :", float((Ec - E0).norm() / E0.norm()))

    g.steps = 90
    sim = yt.Simulation(g, dev, dtype=dt64)
    sim.wave = torch.randn(g.steps, generator=gen, dtype=dt64).to(dev)
    g.spec = dict(g.spec, k_mon=yt.Grid(60, 0.42, n_lat=6).spec["k_mon"])
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"])
    cy.wave = sim.wave.cpu().numpy()
    cy.set_poles(COEF, MCOEF)
    a, b = cu.interior_interval(cy)
    W = weights(P, g.n, gen, 17, 30)
    E0, d0 = both(lambda T, Wg: cu.run(cy, T, W=Wg))
    E1, d1 = both(lambda T, Wg: cu.run(cy, T, W=Wg, reverse=(a, b)))
    sl = slice(a + 1, b + 1)
    print(f"(2) reverse reconstruction with poles, planes [{a + 1}, {b}]: forward", float((E1 - E0).abs().max() / E0.abs().max()),
          " gradient tensors", rel(d1[0][:, sl], d0[0][:, sl]), " pole weights", [rel(x[:, sl], y[:, sl]) for x, y in zip(d1[1:], d0[1:])],
          " drift", cy.last_drift)
