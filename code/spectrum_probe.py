"""Dense spectrum of one canonical pattern around a resonance: Richardson reference (TorchFDTD 20 + 10 nm), Yee
20 nm, and the 60 nm grid with K0/N0 and the classical tensors or the learned closure. Records the zero-order Ex
transmission and the error of all propagating orders at every wavelength.
usage: LH_LAMBDAS_NM=440,442.5,... python spectrum_probe.py PATTERN CLOSURE.pt OUT.json"""
import json
import sys

import numpy as np
import torch

import common as cm
import hodge_build as hb
import metrics as mt
import tfd_fast
import tfd_ref
import train_closure as tc
from gen_data import KEEP, substrate_reference
from gen_testsets import canonical

if __name__ == "__main__":
    tfd_fast.enable()
    name, ckpt, out = sys.argv[1:4]
    rho = canonical()[name]
    o = {}
    for dx in (20, 10):
        ref = tfd_ref.build(dx)
        e = substrate_reference(ref)
        f, _ = tfd_ref.run(ref, tfd_ref.eps_array(ref["spec"], ref["n"], maps=tfd_ref.layer_maps(rho, dx)))
        o[dx] = mt.crop_orders(mt.orders_tfd(f, ref["nq"], dx) / torch.as_tensor(e)[:, None, None, None], 2 * KEEP + 1)
        del ref
        torch.cuda.empty_cache()
    truth = (4 * o[10] - o[20]) / 3
    co = tc.Coarse("cuda")
    net = tc.load_closure(ckpt)
    with torch.no_grad():
        r = rho.cuda()
        Ts = hb.full_subpixel(r, 6)
        res = dict(learned=co.orders(tc.corrected_tensors(Ts, net(r, Ts)))[0].cpu(), K0N0=co.orders(Ts)[0].cpu())
    res.update(yee20=o[20], yee10=o[10])
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // tc.DX, cm.LAMBDAS_NM)), 2 * KEEP + 1)
    rec = dict(pattern=name, lambdas=list(cm.LAMBDAS_NM), truth_t00=[[float(v.real), float(v.imag)] for v in truth[:, 0, 0, 0]])
    for k, v in res.items():
        rec[f"{k}_t00"] = [[float(z.real), float(z.imag)] for z in v[:, 0, 0, 0]]
        rec[f"{k}_err"] = mt.rel_error(v, truth, mask).numpy().round(4).tolist()
    json.dump(rec, open(out, "w"), indent=1)
    T = lambda key: np.abs(np.array(rec[key])[:, 0] + 1j * np.array(rec[key])[:, 1]) ** 2 / cm.N_SIO2
    print("lambda   |t00|^2/n: truth   learned  K0N0   yee20 | err learned  yee20")
    for i, l in enumerate(cm.LAMBDAS_NM):
        print(f"{l:6.1f}  {T('truth_t00')[i]:.4f}  {T('learned_t00')[i]:.4f}  {T('K0N0_t00')[i]:.4f}  {T('yee20_t00')[i]:.4f}"
              f" | {rec['learned_err'][i]:.3f}  {rec['yee20_err'][i]:.3f}")
