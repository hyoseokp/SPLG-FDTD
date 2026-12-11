"""Held-out errors of every model against the Richardson reference and against the 10 nm grid alone.

usage: LH_LAMBDAS_NM=... python ref_choice.py DATA OUT.npz"""
import sys

DATA, OUT = sys.argv[1:3]
sys.argv = sys.argv[:1]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_sin as ts  # noqa: E402
import common as cm  # noqa: E402
import metrics as mt  # noqa: E402

dev = "cuda"
rho, R, o20, o10, seed, meta = ts.load(DATA)
va = np.flatnonzero(seed % 10 == 0)[:48]
mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 60, cm.LAMBDAS_NM)), 2 * ts.KEEP + 1).numpy()
refs = {"richardson": R[va], "10nm": o10[va]}
pred = {"yee20": o20[va], "yee10": o10[va]}
res = {f"{p}|{r}": mt.rel_error(x, t, mask).numpy() for p, x in pred.items() for r, t in refs.items()}
co = ts.Coarse(dev)
net = ts.ClosureSiN().to(dev)
net.load_state_dict(torch.load("_closure_sin/closure.pt", map_location=dev))
out = {"classical60": [], "learned60": []}
with torch.no_grad():
    for v in va:
        r = rho[v:v + 1].to(dev).float()
        T, W = co.classical(r)
        out["classical60"].append(co.orders(T, list(W)).cpu())
        out["learned60"].append(co.orders(*ts.apply_closure(net, r, T, W, co.eps_inf)).cpu())
for p, x in out.items():
    x = torch.cat(x).to(R.dtype)
    for r, t in refs.items():
        res[f"{p}|{r}"] = mt.rel_error(x, t, mask).numpy()
lam = np.array(cm.LAMBDAS_NM)
for k in sorted(res):
    e = res[k]
    print(f"{k:24s} mean {100 * e.mean():5.2f}  p90 {100 * np.quantile(e, 0.9):5.2f}  <470 nm {100 * e[:, lam < 470].mean():5.2f}")
for r in refs:
    print(r, "stacks where learned beats 20 nm:", int((res[f"learned60|{r}"].mean(1) < res[f"yee20|{r}"].mean(1)).sum()), "of", len(va))
np.savez(OUT, lambdas=lam, seed=seed[va], **{k.replace("|", "_vs_"): v for k, v in res.items()})
