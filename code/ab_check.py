"""A/B check of a solver revision: exit field and gradients of the production coarse configuration (float32, random
octant tensors, two poles with M, active planes, reverse reconstruction), saved to OUT.pt for comparison.
usage: python ab_check.py OUT.pt [WIDTH_UM]"""
import json
import os
import sys

L = float(sys.argv[2]) if len(sys.argv) > 2 else 4.8
os.environ["LH_PERIOD_NM"] = str(int(round(L * 1000)))
os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
import tio2  # noqa: E402
tio2.install(1200, 60.0)
import torch  # noqa: E402

import cuda_yee as cu  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev = "cuda"
fit = json.load(open("k0n0_coarse_tio2.json"))["60"]
g = yt.Grid(60, 0.42)
sim = yt.Simulation(g, dev)
P, N = g.nz + 1, g.n
cy = cu.CudaYee(sim, fit["k0"], fit["n0"])
eps_inf, coef, _ = tio2.fit_poles(60, 0.42)
cy.set_poles(coef, fit["m"])
a, b = cu.interior_interval(cy)
lo, hi = a + 4, b - 4
gen = torch.Generator(device=dev).manual_seed(0)
T3 = torch.zeros(1, P, 8, 6, N, N, device=dev)
T3[:, :, :, :3] = 0.5
T3[:, lo:hi + 1, :, :3] += 0.1 * torch.rand(1, hi - lo + 1, 8, 3, N, N, device=dev, generator=gen)
T3[:, lo:hi + 1, :, 3:] = 0.02 * (torch.rand(1, hi - lo + 1, 8, 3, N, N, device=dev, generator=gen) - 0.5)
T3.requires_grad_(True)
W = []
for p in (P, P, P - 1):
    w = torch.zeros((1, p, N, N), device=dev)
    w[:, lo + 2:hi - 1] = 0.3 + 0.2 * torch.rand(1, hi - lo - 3, N, N, device=dev, generator=gen)
    W.append(w.requires_grad_(True))
E = cu.run(cy, T3, W=W, active=(lo - 3, hi + 3), reverse="auto", trace="device")
(E.abs() ** 2).sum().backward()
torch.save(dict(E=E.detach().cpu(), dT=T3.grad.cpu(), dW=[w.grad.cpu() for w in W]), sys.argv[1])
print("saved", sys.argv[1], float(E.abs().max()))
