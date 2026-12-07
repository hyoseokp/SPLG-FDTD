"""The closure network evaluated in strips (ClosureSiN.tiled) against the whole domain at once: corrections and the gradient of a random
linear functional with respect to the voxels, with the trained SiN closure on a random 2.4 um stack.
usage: python test_closure_tile.py CLOSURE.pt"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LH_PERIOD_NM", "2400")
import torch  # noqa: E402

import sin  # noqa: E402
import train_sin as tt  # noqa: E402

dev = "cuda"
CL = Path(sys.argv[1])
co = tt.Coarse(dev)
ar = json.load(open(CL.with_name("args.json")))
net = tt.ClosureSiN(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
net.load_state_dict(torch.load(CL, map_location=dev))
rho0 = sin.random_sin(3)[0][None].to(dev)
rel = lambda x, y: float((x - y).abs().max() / y.abs().max())
res = []
for rows in (0, 16, 7):
    torch.cuda.reset_peak_memory_stats()
    rho = rho0.clone().requires_grad_(True)
    T, W = co.classical(rho)
    dT, dW = net.tiled(rho, T, rows) if rows else net(rho, T)
    g = torch.Generator(device=dev).manual_seed(1)
    ((dT * torch.randn(dT.shape, device=dev, generator=g)).sum() + (dW * torch.randn(dW.shape, device=dev, generator=g)).sum()).backward()
    res.append((dT.detach(), dW.detach(), rho.grad.detach()))
    print(f"rows {rows}: peak {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB", flush=True)
for k, rows in ((1, 16), (2, 7)):
    print(f"rows {rows} against the whole domain: dT {rel(res[k][0], res[0][0]):.1e}  dW {rel(res[k][1], res[0][1]):.1e}  d/drho {rel(res[k][2], res[0][2]):.1e}")
