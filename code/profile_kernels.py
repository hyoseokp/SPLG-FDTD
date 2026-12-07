"""Per-kernel GPU time of one forward + gradient run of the production coarse configuration (torch profiler, CUDA
activity; CuPy kernels included). usage: python profile_kernels.py WIDTH_UM [H_NM]"""
import sys

from torch.profiler import ProfilerActivity, profile

sys.argv += [] if len(sys.argv) > 1 else ["9.6"]
import profile_grad as pg  # noqa: E402  (runs the timing once, then we profile one more call)

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    pg.grad()
    pg.torch.cuda.synchronize()
tot = {}
for e in prof.key_averages():
    if e.device_type.name == "CUDA" or getattr(e, "self_device_time_total", 0) > 0:
        t = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
        tot[e.key] = (t, e.count)
s = sum(v[0] for v in tot.values())
for k, (t, c) in sorted(tot.items(), key=lambda kv: -kv[1][0])[:25]:
    print(f"{k[:60]:60s} {t / 1e6:7.3f} s {100 * t / s:5.1f} %  x{c}")
print(f"total kernel time {s / 1e6:.3f} s")
