"""Observed convergence order of the reference on freeform layers: TorchFDTD at 30 nm for held-out layers,
together with the stored 20 and 10 nm orders. For o_h = o + C h^p the ratio
||o30 - o20|| / ||o20 - o10|| = (3^p - 2^p) / (2^p - 1), 5/3 for p = 2.
usage: python conv_order.py DATA_DIRS COUNT OUT.json"""
import json
import sys

import numpy as np
import torch
from scipy.optimize import brentq

import common as cm
import metrics as mt
import tfd_fast
import tfd_ref
import train_closure as tc
from gen_data import KEEP, substrate_reference

DX = 30


def order(r):
    f = lambda p: (3 ** p - 2 ** p) / (2 ** p - 1) - r
    return brentq(f, 0.05, 8.0) if f(0.05) < 0 < f(8.0) else float("nan")


if __name__ == "__main__":
    tfd_fast.enable()                                      # forward only, identical fields
    rho, truth, o20, o10, seed = tc.load(sys.argv[1])
    count = int(sys.argv[2])
    idx = np.flatnonzero(seed % 10 == 0)[:count]
    ref = tfd_ref.build(DX)
    e_ref = substrate_reference(ref)
    mask = torch.as_tensor(mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // tc.DX, cm.LAMBDAS_NM)),
                                          2 * KEEP + 1)).bool()
    nrm = lambda a: torch.sqrt((a.abs() ** 2 * mask[:, None]).sum((-1, -2, -3)))
    ratio, rel_d = [], []
    for i in idx:
        f, _ = tfd_ref.run(ref, tfd_ref.eps_array(ref["spec"], ref["n"], maps=tfd_ref.layer_maps(rho[i:i + 1], DX)))
        o30 = mt.crop_orders(mt.orders_tfd(f, ref["nq"], DX) / torch.as_tensor(e_ref)[:, None, None, None], 2 * KEEP + 1)
        a, b = o20[i], o10[i]
        ratio.append((nrm(o30 - a) / nrm(a - b)).numpy())
        rel_d.append((nrm(a - b) / nrm(truth[i])).numpy())
        print(int(seed[i]), np.round(ratio[-1], 3), flush=True)
    ratio = np.array(ratio)
    p = np.vectorize(order)(ratio)
    out = dict(dx=DX, seeds=seed[idx].tolist(), lambdas=cm.LAMBDAS_NM, ratio=ratio.tolist(), order=p.tolist(),
               ratio_median_per_lambda=np.median(ratio, 0).round(3).tolist(),
               order_median_per_lambda=np.nanmedian(p, 0).round(2).tolist(),
               rel_diff_20_10=np.array(rel_d).mean(0).round(4).tolist())
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print("median ratio per lambda (5/3 for p = 2):", out["ratio_median_per_lambda"])
    print("median observed order per lambda:", out["order_median_per_lambda"])
