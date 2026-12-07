"""Forward and gradient time of the coarse 60 nm solver in the production configuration (dispersion stencils, octant
couplings, two poles with the coupling M, kernels on the active planes, reverse-reconstruction adjoint).
usage: python profile_grad.py WIDTH_UM [H_NM]"""
import json
import os
import sys
import time

L = float(sys.argv[1])
H = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
os.environ["LH_PERIOD_NM"] = str(int(round(L * 1000)))
os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
import tio2  # noqa: E402
tio2.install(H, 60.0)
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
T3 = torch.zeros(1, P, 8, 6, N, N, device=dev)
T3[:, :, :, :3] = 0.5
T3[:, lo:hi + 1, :, 3:] = 0.01
T3.requires_grad_(True)
W = [torch.zeros((1, P, N, N), device=dev), torch.zeros((1, P, N, N), device=dev), torch.zeros((1, P - 1, N, N), device=dev)]
for w in W:
    w[:, lo + 2:hi - 1] = 0.5
    w.requires_grad_(True)
act = (lo - 3, hi + 3)
cells = P * N * N * g.steps


def fwd():
    with torch.no_grad():
        return cu.run(cy, T3, W=W, active=act)


def grad():
    E = cu.run(cy, T3, W=W, active=act, reverse="auto", trace="device")
    (E.abs() ** 2).sum().backward()


for name, f in (("forward", fwd), ("forward + gradient", grad)):
    f()
    torch.cuda.synchronize()
    t0 = time.time()
    f()
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"{name:20s} {dt:7.3f} s  {dt / cells * 1e9:6.2f} ns per cell-step", flush=True)
print(f"grid {N}x{N}x{P}, {g.steps} steps, interior [{a}, {b}], active {act}, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
