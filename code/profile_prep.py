"""Where does the non-solver part of one design gradient go? Per-stage forward / backward GPU time of the torch
pipeline rho -> classical octant tensors and pole weights -> closure -> solver inputs (S, OD), plus a torch-profiler
table of its kernels. usage: python profile_prep.py WIDTH_UM"""
import os
import sys
import time

L = float(sys.argv[1]) if len(sys.argv) > 1 else 9.6
os.environ["LH_PERIOD_NM"] = str(int(round(L * 1000)))
os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
os.environ["LH_TIO2_H"], os.environ["LH_TIO2_T_FS"] = "1200", "60"
import tio2  # noqa: E402
tio2.install(1200, 60.0)
import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

import cuda_yee as cu  # noqa: E402
import train_tio2 as tt  # noqa: E402

dev = "cuda"
co = tt.Coarse(dev)
net = tt.ClosureTiO2(64, 4).to(dev)
n20 = int(round(L * 1000)) // 20
rho0 = (torch.rand(1, 60, n20, n20, device=dev) > 0.5).float()


def sync_time(f, k=3):
    f()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(k):
        f()
    torch.cuda.synchronize()
    return (time.time() - t0) / k * 1e3


def stages(backward):
    r = rho0.clone().requires_grad_(backward)
    t = {}
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    ev[0].record()
    T, W = co.classical(r)
    ev[1].record()
    Tn, Wn = tt.apply_closure(net, r, T, W, co.eps_inf)
    ev[2].record()
    Sx, Sy, Sz, XY, OD = cu.plane_inputs(Tn)
    ev[3].record()
    loss = Sx.sum() + Sy.sum() + Sz.sum() + OD.sum() + sum(w.sum() for w in Wn)
    if backward:
        loss.backward()
    ev[4].record()
    torch.cuda.synchronize()
    for i, k in enumerate(("classical", "closure (CNN + corrections)", "plane_inputs (sqrt, pairs)", "backward (all)")):
        t[k] = ev[i].elapsed_time(ev[i + 1])
    return t


stages(True)
for k, v in stages(True).items():
    print(f"{k:32s} {v:8.1f} ms")
print(f"total prep fwd+bwd {sync_time(lambda: stages(True)):8.1f} ms")
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    stages(True)
    torch.cuda.synchronize()
rows = []
for e in prof.key_averages():
    t = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
    if t > 0:
        rows.append((t, e.count, e.key))
s = sum(r[0] for r in rows)
for t, c, k in sorted(rows, reverse=True)[:22]:
    print(f"{k[:70]:70s} {t / 1e3:7.1f} ms {100 * t / s:5.1f} % x{c}")
print(f"kernel total {s / 1e3:.1f} ms, {len(rows)} kinds, {sum(r[1] for r in rows)} launches")
