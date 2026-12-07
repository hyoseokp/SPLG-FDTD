"""Evaluate classical, dispersion-only and learned 60 nm schemes on the canonical out-of-distribution set
against the Richardson reference (and the 20 nm / 10 nm grids for scale).

usage: python eval_testsets.py TESTSET.npz CLOSURE.pt OUT.json"""
import json
import sys

import numpy as np
import torch

import common as cm
import hodge_build as hb
import metrics as mt
import train_closure as tc

if __name__ == "__main__":
    d = np.load(sys.argv[1])
    dev = "cuda"
    rho = torch.tensor(d["rho"].astype(np.float32))
    truth = torch.tensor((4 * d["o10"] - d["o20"]) / 3)
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // tc.DX, cm.LAMBDAS_NM)), 2 * tc.KEEP + 1).numpy()
    co = tc.Coarse(dev)
    import json as _j, pathlib as _pl
    _args = _pl.Path(sys.argv[2]).with_name("args.json")
    _a = _j.load(open(_args)) if _args.exists() else {}
    net = tc.ClosureNet(width=_a.get("width", 64), depth=_a.get("depth", 4), nsets=_a.get("nsets", 3)).to(dev)
    net.load_state_dict(torch.load(sys.argv[2], map_location=dev))
    res = tc.evaluate(co, net, rho, truth, mask, 8, dev)
    m = torch.as_tensor(mask)
    res["yee20"] = mt.rel_error(torch.tensor(d["o20"]), truth, m).numpy()
    res["yee10"] = mt.rel_error(torch.tensor(d["o10"]), truth, m).numpy()
    names = [str(n) for n in d["name"]]
    out = {k: {n: v[i].round(4).tolist() for i, n in enumerate(names)} for k, v in res.items()}
    out["summary"] = {k: dict(mean=float(v.mean()), max=float(v.max())) for k, v in res.items()}
    json.dump(dict(lambdas=cm.LAMBDAS_NM, **out), open(sys.argv[3], "w"), indent=1)
    for k, v in out["summary"].items():
        print(f"{k:>20}: mean {v['mean']:.4f}  max {v['max']:.4f}")
