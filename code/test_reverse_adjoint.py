"""Validation: the reverse-reconstruction adjoint (interface record, no checkpoints) against the checkpointed
adjoint of the same scheme. (1) double precision, random tensors on every interior plane, short run: forward
identical, gradient on the reconstructed planes equal to round-off; (2) single precision, full-length run with
a trained closure: gradient agreement, reconstruction drift and peak GPU memory of both passes.
usage: python test_reverse_adjoint.py CLOSURE.pt"""
import json
import sys

import numpy as np
import torch

import common as cm
import cuda_yee as cu
import hodge_build as hb
import train_closure as tc
import yee3d_torch as yt

dev = "cuda"
FIT = json.load(open("k0n0_fit.json"))["0.42"]


def grads(cy, T, W, reverse, trace="device"):
    Tg = T.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    E = cu.run(cy, Tg, reverse=reverse, trace=trace)
    (W * E).real.sum().backward()
    torch.cuda.synchronize()
    return E.detach(), Tg.grad, torch.cuda.max_memory_allocated() / 2 ** 30


if __name__ == "__main__":
    # (1) double precision, short run, every interior plane distinct
    torch.manual_seed(0)
    g = yt.Grid(60, 0.42, n_lat=6)
    g.steps = 90
    sim = yt.Simulation(g, dev, dtype=torch.float64)
    sim.wave = torch.randn(g.steps, device=dev, dtype=torch.float64)
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"])
    cy.wave = sim.wave.cpu().numpy()
    a, b = cu.interior_interval(cy)
    rho = torch.rand(1, 36, 36, generator=torch.Generator().manual_seed(1))
    T = yt.Hodge(hb.full_subpixel(rho, 6).to(dev, torch.float64)).plane_tensors(g)
    T = T * (1 + 0.05 * torch.rand_like(T[:, :, :1, :1]))           # perturb every plane
    W = torch.randn(1, len(cm.LAMBDAS_NM), 2, g.n, g.n, device=dev, dtype=torch.complex128)
    E0, d0, _ = grads(cy, T, W, None)
    E1, d1, _ = grads(cy, T, W, (a, b))
    sl = slice(a + 1, b + 1)
    print(f"interior node planes [{a}, {b}] of {g.nz + 1}; source plane {g.spec['k_src']}, monitor {g.spec['k_mon']}")
    print("fp64 forward  max |E_rev - E_ckpt| / max|E| :", float((E1 - E0).abs().max() / E0.abs().max()))
    print("fp64 gradient on [a+1, b], relative          :", float((d1[:, sl] - d0[:, sl]).norm() / d0[:, sl].norm()))
    print("fp64 reconstruction drift (initial state)     :", cy.last_drift)

    # (2) single precision, full run, trained closure
    g = yt.Grid(tc.DX, tc.COURANT)
    sim = yt.Simulation(g, dev)
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"])
    net = tc.load_closure(sys.argv[1], dev).eval()
    rho = cm.random_patterns(2, torch.Generator().manual_seed(7))["rho"].to(dev)
    with torch.no_grad():
        Ts = hb.full_subpixel(rho, 6)
        T = yt.Hodge(tc.corrected_tensors(Ts, net(rho, Ts))).plane_tensors(g)
    W = torch.randn(2, len(cm.LAMBDAS_NM), 2, g.n, g.n, device=dev, dtype=torch.complex64)
    E0, d0, m0 = grads(cy, T, W, None)
    E1, d1, m1 = grads(cy, T, W, "auto")
    drift = cy.last_drift / float(max(E0.abs().max(), 1e-30))
    E2, d2, m2 = grads(cy, T, W, "auto", trace="cpu")
    a, b = cu.interior_interval(cy)
    sl = slice(a + 1, b + 1)
    out = dict(interval=[a, b], planes=g.nz + 1, steps=g.steps,
               fp32_forward=float((E1 - E0).abs().max() / E0.abs().max()),
               fp32_grad=float((d1[:, sl] - d0[:, sl]).norm() / d0[:, sl].norm()),
               fp32_grad_cpu_trace=float((d2[:, sl] - d0[:, sl]).norm() / d0[:, sl].norm()),
               
               drift_abs=cy.last_drift, peak_gib_ckpt=m0, peak_gib_reverse_device=m1, peak_gib_reverse_cpu=m2)
    print(json.dumps(out, indent=1))
    json.dump(out, open("../paper/figdata/reverse_adjoint.json", "w"), indent=1)
