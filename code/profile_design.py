"""Time breakdown of one design gradient of the production TiO2 configuration (60 nm grid, closure, two poles with M,
octant couplings, active planes, reverse-reconstruction adjoint with the record in host memory): wall time per
stage (CUDA events) and GPU time per kernel group (torch profiler, separate windows for the forward and the
backward passes). usage: python profile_design.py WIDTH_UM"""
import json
import os
import sys
from collections import defaultdict

L = float(sys.argv[1]) if len(sys.argv) > 1 else 9.6
os.environ["LH_PERIOD_NM"] = str(int(round(L * 1000)))
os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
os.environ["LH_TIO2_H"], os.environ["LH_TIO2_T_FS"] = "1200", "60"
import tio2  # noqa: E402
tio2.install(1200, 60.0)
import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from engine import cu  # noqa: E402
import train_tio2 as tt  # noqa: E402

dev = "cuda"
co = tt.Coarse(dev)
net = tt.ClosureTiO2(64, 4).to(dev)
act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
n20 = int(round(L * 1000)) // 20
rho0 = (torch.rand(1, 60, n20, n20, device=dev) > 0.5).float()


def run(prof=None):
    """One design gradient; returns stage times (ms) from CUDA events."""
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
    r = rho0.clone().requires_grad_(True)
    ev[0].record()
    T, W = co.classical(r)
    ev[1].record()
    Tn, Wn = tt.apply_closure(net, r, T, W, co.eps_inf)
    ev[2].record()
    xs = [x.detach().requires_grad_(True) for x in (Tn, *Wn)]  # solver inputs cut from the preprocessing graph
    E = cu.run(co.cy, xs[0], W=xs[1:], reverse="auto", trace="cpu", active=act)
    loss = E.abs().sum()
    ev[3].record()
    if prof:                                                    # forward window ends, backward window starts
        prof[0].stop()
        prof[1].start()
    ev[4].record()
    loss.backward()                                             # solver backward (reconstruction + adjoint)
    ev[5].record()
    torch.autograd.backward([Tn, *Wn], [x.grad for x in xs])   # closure, CNN and classical backward
    ev[6].record()
    torch.cuda.synchronize()
    return dict(classical=ev[0].elapsed_time(ev[1]), closure=ev[1].elapsed_time(ev[2]), solver_fwd=ev[2].elapsed_time(ev[3]),
                solver_bwd=ev[4].elapsed_time(ev[5]), prep_bwd=ev[5].elapsed_time(ev[6]))


run()
st = run()
GROUPS = [("fe1", "solver: E half step (curl H, - M sum J)"), ("fe2", "solver: E half step (S K0 S g, octant O, src, DFT)"),
          ("f3", "solver: H half step (curl E)"), ("f4", "solver: H half step (N0 stencil) / adjoint N0^T"),
          ("adefm", "solver: pole update (M e)"), ("a2c", "adjoint: F2^T (K0 stencils, dS)"),
          ("o3a", "adjoint: octant O^T and dOD"), ("adeam", "adjoint: pole transpose (M e), dW"),
          ("jsubam", "adjoint: J subtraction transpose (M gbar)"), ("mst", "adjoint: M t"),
          ("a3a", "adjoint: curl E^T (+CPML)"), ("a3b", "adjoint: curl E^T (+CPML)"), ("a1a", "adjoint: curl H^T (+CPML)"),
          ("a1b", "adjoint: curl H^T (+CPML)"), ("kot", "prep: subpixel smoothing (fused)"), ("corr", "prep: network Cholesky (fused)"),
          ("implicit_gemm", "prep: CNN convolutions"), ("nchwToNhwc", "prep: CNN convolutions"), ("nhwcToNchw", "prep: CNN convolutions"),
          ("Gelu", "prep: CNN convolutions"), ("Replication", "prep: CNN input padding"), ("fft", "prep: Gaussian smoothing (FFT)"),
          ("Memcpy HtoD", "record: host <-> device copies"), ("Memcpy DtoH", "record: host <-> device copies"),
          ("index", "record: halo planes gather / scatter"), ("Fill", "torch: zero fills"), ("Memcpy DtoD", "torch: device copies")]


def group(name):
    for key, g in GROUPS:
        if key.lower() in name.lower():
            return g
    return "torch: other elementwise"


tot, other = defaultdict(float), defaultdict(float)
p1 = profile(activities=[ProfilerActivity.CUDA])
p2 = profile(activities=[ProfilerActivity.CUDA])
p1.start()
run((p1, p2))
p2.stop()
for tag, p in (("forward", p1), ("backward", p2)):
    for e in p.key_averages():
        t = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
        if t > 0:
            g = group(e.key)
            if g.startswith("solver") and tag == "backward" and not g.endswith("N0^T"):
                g = g.replace("solver:", "reconstruction:")
            tot[g] += t / 1e3
            if g == "torch: other elementwise":
                other[e.key] += t / 1e3
wall = sum(st.values())
print(f"width {L} um, grid {co.grid.n}x{co.grid.n}x{co.P}, {co.grid.steps} steps, GPU {torch.cuda.get_device_name(0)}")
print("\nstage                         ms      %")
for k, v in st.items():
    print(f"{k:24s} {v:9.1f} {100 * v / wall:6.1f}")
print(f"{'total (wall)':24s} {wall:9.1f}")
gpu = sum(tot.values())
print("\nkernel group                                         GPU ms      %")
for g, v in sorted(tot.items(), key=lambda kv: -kv[1]):
    print(f"{g:52s} {v:8.1f} {100 * v / gpu:6.1f}")
print(f"{'total GPU kernel time':52s} {gpu:8.1f}   (wall {wall:.1f} ms)")
print("\nlargest ungrouped kernels:")
for k, v in sorted(other.items(), key=lambda kv: -kv[1])[:8]:
    print(f"  {k[:90]:90s} {v:7.1f} ms")
json.dump(dict(width_um=L, stages_ms=st, groups_ms=dict(tot), gpu=torch.cuda.get_device_name(0)),
          open(f"../tmp/profile_design_{L:g}.json", "w"), indent=1)
