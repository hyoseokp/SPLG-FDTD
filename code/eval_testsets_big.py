"""Evaluate the closure on larger periodic patches (3.6 um, LH_PERIOD_NM=3600) never seen in training.
usage: LH_PERIOD_NM=3600 python eval_testsets_big.py DATA_DIR CLOSURE.pt OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import common as cm
import metrics as mt
import train_closure as tc

if __name__ == "__main__":
    assert cm.PERIOD_NM == 3600, "set LH_PERIOD_NM=3600"
    dev = "cuda"
    rho, truth, o20, o10, seed = tc.load(sys.argv[1])
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // tc.DX, cm.LAMBDAS_NM)), 2 * tc.KEEP + 1).numpy()
    co = tc.Coarse(dev)
    args = Path(sys.argv[2]).with_name("args.json")
    a = json.load(open(args)) if args.exists() else {}
    net = tc.ClosureNet(width=a.get("width", 64), depth=a.get("depth", 4), nsets=a.get("nsets", 3)).to(dev)
    net.load_state_dict(torch.load(sys.argv[2], map_location=dev))
    res = tc.evaluate(co, net, rho, truth, mask, 4, dev)
    m = torch.as_tensor(mask)
    res["yee20"] = mt.rel_error(o20, truth, m).numpy()
    res["yee10"] = mt.rel_error(o10, truth, m).numpy()
    summ = {k: dict(mean=float(v.mean()), p90=float(np.quantile(v, 0.9)), mean_per_lambda=v.mean(0).round(4).tolist())
            for k, v in res.items()}
    json.dump(dict(n=len(rho), period_nm=cm.PERIOD_NM, summary=summ), open(sys.argv[3], "w"), indent=1)
    for k, v in summ.items():
        print(f"{k:>20}: mean {v['mean']:.4f}  p90 {v['p90']:.4f}")
