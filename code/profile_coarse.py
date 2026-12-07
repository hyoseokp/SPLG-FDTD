"""Where does the time of one 60 nm step go? Forward time of the coarse solver with features added one by one
(plain Yee, dispersion stencils K0/N0, octant couplings, Lorentz poles, pole coupling M) at a given lateral size.
usage: python profile_coarse.py WIDTH_UM [H_NM]"""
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
T3 = torch.zeros(1, P, 8, 6, N, N, device=dev)
T3[:, :, :, :3] = 0.5
T3[:, 18:41, :, 3:] = 0.01                                  # couplings only around the slab
W = [torch.full((1, P, N, N), 0.5, device=dev), torch.full((1, P, N, N), 0.5, device=dev), torch.full((1, P - 1, N, N), 0.5, device=dev)]
for w in W:
    w[:, :20] = 0
    w[:, 40:] = 0
eps_inf, coef, _ = tio2.fit_poles(60, 0.42)


def bench(name, cy, T, Wp, active=None):
    with torch.no_grad():
        E = cu.run(cy, T, W=Wp, active=active)
        torch.cuda.synchronize()
        t0 = time.time()
        cu.run(cy, T, W=Wp, active=active)
        torch.cuda.synchronize()
    bench.last = E
    dt = time.time() - t0
    print(f"{name:42s} {dt:7.3f} s  {dt / (P * N * N * g.steps) * 1e9:6.2f} ns per cell-step", flush=True)
    return dt


T2 = yt.Hodge(torch.full((1, 4, 4, N, N), 0.5, device=dev)).plane_tensors(g)
cy = cu.CudaYee(sim, None, None)
bench("plain Yee (quadrant tensors)", cy, T2, None)
cy = cu.CudaYee(sim, fit["k0"], fit["n0"])
bench("+ dispersion stencils K0, N0", cy, T2, None)
bench("+ octant couplings (3D)", cy, T3, None)
cy.set_poles(coef)
bench("+ Lorentz poles (2)", cy, T3, W)
cy.set_poles(coef, fit["m"])
bench("+ pole coupling M", cy, T3, W)
Ef = bench.last
bench("  same, kernels on active planes 15..43", cy, T3, W, active=(15, 43))
print("  max |E_active - E_full| / max |E| :", float((bench.last - Ef).abs().max() / Ef.abs().max()))
print(f"grid {N}x{N}x{P}, {g.steps} steps")
