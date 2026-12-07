"""Validation of the strip decomposition (dist_yee) against the single periodic domain, with the production physics of
the TiO2 coarse solver (K0 / N0 stencils, random octant couplings, two poles with M, active planes, reverse
reconstruction, also with a segmented record): exit-plane DFT and gradients with respect to the solver inputs, for 1, 2,
4 and 8 strips on one GPU (LocalComm). usage: python test_dist.py [float32]"""
import json
import os
import sys

os.environ.setdefault("LH_PERIOD_NM", "4800")
os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
import tio2  # noqa: E402
tio2.install(1200, 60.0)
import torch  # noqa: E402

import cuda_yee as cu  # noqa: E402
import dist_yee as dy  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dt = torch.float32 if "float32" in sys.argv else torch.float64
dev = "cuda"
fit = json.load(open("k0n0_coarse_tio2.json"))["60"]
ei, coef, _ = tio2.fit_poles(60, 0.42)


def make_cy(device):
    g = yt.Grid(60, 0.42)
    cy = cu.CudaYee(yt.Simulation(g, device, dtype=dt), fit["k0"], fit["n0"])
    cy.set_poles(coef, fit["m"])
    return cy


cy = make_cy(dev)
P, N = cy.g.nz + 1, cy.g.n
a, b = cu.interior_interval(cy)
lo, hi = a + 4, b - 4
gen = torch.Generator(device=dev).manual_seed(0)
T3 = torch.zeros(1, P, 8, 6, N, N, device=dev, dtype=dt)
T3[:, :, :, :3] = 0.5
T3[:, lo:hi + 1, :, :3] += 0.1 * torch.rand(1, hi - lo + 1, 8, 3, N, N, device=dev, generator=gen, dtype=dt)
T3[:, lo:hi + 1, :, 3:] = 0.02 * (torch.rand(1, hi - lo + 1, 8, 3, N, N, device=dev, generator=gen, dtype=dt) - 0.5)
Sx, Sy, Sz, _, OD = cu.plane_inputs(T3)
leaves = [t.detach().clone().requires_grad_(True) for t in (Sx, Sy, Sz, OD)]
W = []
for p in (P, P, P - 1):
    w = torch.zeros((1, p, N, N), device=dev, dtype=dt)
    w[:, lo + 2:hi - 1] = 0.3 + 0.2 * torch.rand(1, hi - lo - 3, N, N, device=dev, generator=gen, dtype=dt)
    W.append(w.requires_grad_(True))
act = (lo - 3, hi + 3)
wgt = torch.randn(1, cy.dft.shape[1], 2, N, N, device=dev, dtype=dt, generator=gen)


def loss_of(E):
    return (wgt * (E.real ** 2 + E.imag ** 2)).sum()


def grads(E):
    for t in (*leaves, *W):
        t.grad = None
    loss_of(E).backward()
    return [t.grad.clone() for t in (*leaves, *W)]


E0 = cu.run_planes(cy, *leaves[:3], None, leaves[3], W=W, reverse="auto", trace="device", active=act)
g0 = grads(E0)
rel = lambda x, y: float((x - y).abs().max() / y.abs().max())
names = ["Sx", "Sy", "Sz", "OD", "Wx", "Wy", "Wz"]
print(f"{str(dt)}, grid {N}x{N}x{P}, {cy.g.steps} steps")
Es = cu.run_planes(cy, *leaves[:3], None, leaves[3], W=W, reverse="auto", trace="device", active=act, segments=3)
gs = grads(Es)
print("single domain, 3 segments: E %.2e  grads " % rel(Es.detach(), E0.detach()) + "  ".join(f"{n} {rel(x, y):.1e}" for n, x, y in zip(names, gs, g0)))
for ns, seg, tr in ((1, 1, "device"), (2, 1, "device"), (4, 1, "device"), (8, 1, "device"), (4, 3, "device"), (2, 4, "cpu")):
    cys = dy.make_strips(make_cy, N, ns)
    inputs = []
    for s in range(ns):
        r0, r1 = dy.strip_rows(N, ns, s)
        gt = lambda t: dy.ghosted(t, r0, r1)
        inputs.append((gt(leaves[0]), gt(leaves[1]), gt(leaves[2]), gt(leaves[3]), [gt(w) for w in W]))
    Es = dy.run_strips(dy.LocalComm(), cys, inputs, reverse="auto", trace=tr, active=act, segments=seg)
    E1 = torch.cat(Es, -2)
    g1 = grads(E1)
    print(f"{ns} strips, {seg} segments, record {tr}: E {rel(E1.detach(), E0.detach()):.2e}  grads " + "  ".join(f"{n} {rel(x, y):.1e}" for n, x, y in zip(names, g1, g0)))
