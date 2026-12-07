"""Validation of the full 3D (octant) operator in the fused CUDA solver, double precision, short random drive:
(1) forward and hand-written adjoint against autograd of the torch reference, with random SPD octant tensors on
every node (all xy, xz, yz couplings); (2) the octant form of an extruded layer reproduces the quadrant form;
(3) the reverse-reconstruction adjoint with octant couplings equals the checkpointed one."""
import json

import torch

import common as cm
import cuda_yee as cu
import yee3d_torch as yt

dev, dt64 = "cuda", torch.float64
FIT = json.load(open("k0n0_fit.json"))["0.42"]


def random_octants(B, P, N, gen):
    """Random SPD octant tensors [xx, yy, zz, xy, xz, yz] with lambda_max <= 0.9."""
    L = torch.randn(B, P, 8, N, N, 3, 3, generator=gen, dtype=dt64).tril()
    L.diagonal(dim1=-2, dim2=-1).abs_().add_(0.3)
    T = L @ L.transpose(-1, -2)
    T = 0.9 * T / torch.linalg.eigvalsh(T)[..., -1:, None]
    v = torch.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 0, 1], T[..., 0, 2], T[..., 1, 2]], -1)
    return v.permute(0, 1, 2, 5, 3, 4).contiguous().to(dev)              # (B, P, 8, 6, N, N)


def grad_of(fn, T, W):
    Tg = T.detach().clone().requires_grad_(True)
    E = fn(Tg)
    g, = torch.autograd.grad((W * E).real.sum(), Tg)
    return E.detach(), g


if __name__ == "__main__":
    gen = torch.Generator().manual_seed(0)
    g = yt.Grid(60, 0.42, n_lat=6)
    g.steps = 70
    sim = yt.Simulation(g, dev, dtype=dt64, chunk=16)
    sim.wave = torch.randn(g.steps, generator=gen, dtype=dt64).to(dev)
    g.spec = dict(g.spec, k_mon=g.spec["k_src"] + 2)                     # monitor inside the short-run light cone
    k0, n0 = torch.tensor(FIT["k0"], device=dev, dtype=dt64), torch.tensor(FIT["n0"], device=dev, dtype=dt64)
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"], chunk=16)
    cy.wave = sim.wave.cpu().numpy()
    T3 = random_octants(2, g.nz + 1, g.n, gen)
    W = (torch.randn(2, len(cm.LAMBDAS_NM), 2, g.n, g.n, generator=gen, dtype=dt64)
         + 1j * torch.randn(2, len(cm.LAMBDAS_NM), 2, g.n, g.n, generator=gen, dtype=dt64)).to(dev)

    class _H(yt.Hodge):
        def __init__(self, T):
            super().__init__(T[:, 0, :4, :4], k0=k0, n0=n0)
            self.T = T

        def plane_tensors(self, grid):
            return self.T

    Et, gt = grad_of(lambda T: sim.run(_H(T), check_cfl=False), T3, W)
    Ec, gc = grad_of(lambda T: cu.run(cy, T), T3, W)
    print("(1) octant forward  CUDA vs torch :", float((Ec - Et).abs().max() / Et.abs().max()))
    print("    octant gradient CUDA vs torch :", float((gc - gt).norm() / gt.norm()))
    print("    share of the off-diagonal entries in the gradient :", float(gt[:, :, :, 3:].norm() / gt.norm()))

    T2 = torch.rand(2, g.nz + 1, 4, 4, g.n, g.n, generator=gen, dtype=dt64).to(dev) * 0.4
    T2[:, :, :, 0] += 0.4
    T2[:, :, :, 2] += 0.4
    T2[:, :, :, 3] += 0.4
    E2, g2 = grad_of(lambda T: cu.run(cy, T), T2, W)
    E3, g3 = grad_of(lambda T: cu.run(cy, yt.octants_from_planes(T)), T2, W)
    print("(2) extruded as octants: forward", float((E3 - E2).abs().max() / E2.abs().max()),
          " gradient", float((g3 - g2).norm() / g2.norm()))

    g.steps = 90
    sim = yt.Simulation(g, dev, dtype=dt64)
    sim.wave = torch.randn(g.steps, generator=gen, dtype=dt64).to(dev)
    g.spec = dict(g.spec, k_mon=yt.Grid(60, 0.42, n_lat=6).spec["k_mon"])
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"])
    cy.wave = sim.wave.cpu().numpy()
    a, b = cu.interior_interval(cy)
    E0, d0 = grad_of(lambda T: cu.run(cy, T), T3, W)
    E1, d1 = grad_of(lambda T: cu.run(cy, T, reverse=(a, b)), T3, W)
    sl = slice(a + 1, b + 1)
    print(f"(3) reverse reconstruction with octants, planes [{a + 1}, {b}]: forward",
          float((E1 - E0).abs().max() / E0.abs().max()), " gradient", float((d1[:, sl] - d0[:, sl]).norm() / d0[:, sl].norm()),
          " drift", cy.last_drift)
