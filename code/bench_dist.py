"""Multi-GPU check and cost of the strip-decomposed solver (dist_yee, NCCL point-to-point; NVLink within a node).
check: the exit-plane DFT and the gradients of every strip against the single-domain solver on rank 0 (small domain,
production physics: K0 / N0 stencils, random octant couplings, two poles with M, active planes, reverse reconstruction).
bench: forward and gradient wall time of a WIDTH_UM domain on all ranks, peak GPU memory, exchange share.
usage: torchrun --nproc_per_node G bench_dist.py check [WIDTH_UM]
       torchrun --nproc_per_node G bench_dist.py bench WIDTH_UM [--segments S] [--trace auto|device|cpu]"""
import argparse
import json
import math
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("check", "bench"))
ap.add_argument("width", type=float, nargs="?", default=4.8)
ap.add_argument("--segments", type=int, default=1)
ap.add_argument("--trace", default="auto")
ap.add_argument("--out", default="bench_dist.json")
a = ap.parse_args()
world = int(os.environ.get("WORLD_SIZE", "1"))
step = 2 * world // math.gcd(2, world)
N = int(math.ceil(a.width * 1000 / 60 / step)) * step
os.environ["LH_PERIOD_NM"] = str(60 * N)
os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))                 # before any CUDA use of the imports

import tio2  # noqa: E402
tio2.install(1200, 60.0)
import cuda_yee as cu  # noqa: E402
import dist_yee as dy  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dist.init_process_group("nccl")
rank = dist.get_rank()
dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
torch.cuda.set_device(dev)
comm = dy.NcclComm()
fit = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "k0n0_coarse_tio2.json")))["60"]
ei, coef, _ = tio2.fit_poles(60, 0.42)


def make_cy(ny):
    cy = cu.CudaYee(yt.Simulation(yt.Grid(60, 0.42), dev), fit["k0"], fit["n0"])
    cy.set_poles(coef, fit["m"])
    cy.ny = ny
    return cy


nyl = N // world
r0, r1 = dy.strip_rows(N, world, rank)
cy = make_cy(nyl + 2 * dy.GH)
P = cy.g.nz + 1
a_, b_ = cu.interior_interval(cy)
lo, hi = a_ + 4, b_ - 4
act = (lo - 3, hi + 3)


def strip_inputs(rows, seed=0):
    """Random production-like solver inputs of global rows `rows` (generated per global row: same on every rank)."""
    out = []
    for m, (name, p, c) in enumerate((("Sx", P, 1), ("Sy", P, 1), ("Sz", P - 1, 1), ("OD", P, 12), ("Wx", P, 1), ("Wy", P, 1),
                                      ("Wz", P - 1, 1))):
        t = torch.empty((1, p, c, len(rows), N), device=dev)
        for i, r in enumerate(rows.tolist()):
            g = torch.Generator(device=dev).manual_seed(seed * 1000003 + m * 100003 + r)
            t[:, :, :, i] = torch.rand((1, p, c, N), device=dev, generator=g)
        if name.startswith("S"):
            t = (0.5 + 0.1 * t[:, :, 0] * (torch.arange(p, device=dev) >= lo).view(1, -1, 1, 1)
                 * (torch.arange(p, device=dev) <= hi).view(1, -1, 1, 1)).sqrt()
        elif name == "OD":
            t = 0.0025 * (t - 0.5)
            t[:, :lo] = 0
            t[:, hi + 1:] = 0
        else:
            t = (0.3 + 0.2 * t[:, :, 0])
            t[:, :lo + 2] = 0
            t[:, hi - 1:] = 0
        out.append(t.contiguous())
    return out


rows = torch.arange(r0 - dy.GH, r1 + dy.GH, device=dev) % N
X = [t.requires_grad_(True) for t in strip_inputs(rows)]
wgt = torch.randn((1, cy.dft.shape[1], 2, nyl, N), device=dev, generator=torch.Generator(device=dev).manual_seed(5 + rank))


def run_strip():
    return dy.run_strips(comm, [cy], [(X[0], X[1], X[2], X[3], X[4:])], active=act, trace=a.trace, segments=a.segments)[0]


if a.mode == "check":
    E = run_strip()
    ((E.real ** 2 + E.imag ** 2) * wgt).sum().backward()
    grads = [dy.interior(x.grad) for x in X]
    Eg = dy.gather_rows(torch.view_as_real(E).permute(0, 1, 2, 5, 3, 4).contiguous(), comm)      # rows on axis -2
    Gg = [dy.gather_rows(g.contiguous(), comm) for g in grads]
    Wg = dy.gather_rows(wgt, comm)
    if rank == 0:
        one = make_cy(N)
        Xf = [t.requires_grad_(True) for t in strip_inputs(torch.arange(N, device=dev))]
        E1 = cu.run_planes(one, Xf[0], Xf[1], Xf[2], None, Xf[3], W=Xf[4:], reverse="auto", trace="device", active=act)
        ((E1.real ** 2 + E1.imag ** 2) * Wg).sum().backward()
        E1r = torch.view_as_real(E1).permute(0, 1, 2, 5, 3, 4)
        rel = lambda x, y: float((x - y).abs().max() / y.abs().max())
        print(f"{world} GPUs, grid {N}x{N}x{P}: E {rel(Eg, E1r):.2e}  grads " +
              "  ".join(f"{n} {rel(g, x.grad):.1e}" for n, g, x in zip(("Sx", "Sy", "Sz", "OD", "Wx", "Wy", "Wz"), Gg, Xf)), flush=True)
else:
    def timed(f):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.time()
        f()
        torch.cuda.synchronize()
        dist.barrier()
        return time.time() - t0

    def fwd():
        with torch.no_grad():
            run_strip()

    def grad():
        for x in X:
            x.grad = None
        E = run_strip()
        ((E.real ** 2 + E.imag ** 2) * wgt).sum().backward()

    fwd()
    torch.cuda.reset_peak_memory_stats()
    tf = timed(fwd)
    grad()
    torch.cuda.reset_peak_memory_stats()
    tg = timed(grad)
    peak = torch.tensor([torch.cuda.max_memory_allocated() / 2 ** 30], device=dev)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    # exchange cost alone: the forward's exchanges (5 per step) on the same arrays without the kernels
    arrs = [torch.zeros((1, P, cy.ny, N), device=dev) for _ in range(3)]
    def xch():
        for _ in range(cy.g.steps * 5):
            comm.exchange([arrs])
    tx = timed(xch)
    cells = N * N * P
    if rank == 0:
        row = dict(gpus=world, gpu=torch.cuda.get_device_name(0), width_um=60 * N / 1000, grid=[N, N, P], steps=cy.g.steps,
                   segments=a.segments, forward_s=tf, gradient_s=tg, exchange_fwd_s=tx, peak_gib_per_gpu=float(peak),
                   ns_per_cell_step_fwd=tf / (cells * cy.g.steps) * 1e9 * world, ns_per_cell_step_grad=tg / (cells * cy.g.steps) * 1e9 * world)
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
dist.destroy_process_group()
