"""Can a frequency-independent closure place a guided-mode resonance correctly? Fine-tune the closure on one
pattern against a dense Richardson spectrum (all propagating orders) and report the error per wavelength before
and after. If the resonance shift survives this overfit while the other wavelengths stay accurate, the
instantaneous closure is the limit (a frequency-dependent closure is needed); if it disappears, data and loss are.
usage: LH_LAMBDAS_NM=... python overfit_probe.py PATTERN CLOSURE.pt OUT.json [ITERS]"""
import copy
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
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    rho = canonical()[name]
    o = {}
    for dx in (20, 10):
        ref = tfd_ref.build(dx)
        e = substrate_reference(ref)
        f, _ = tfd_ref.run(ref, tfd_ref.eps_array(ref["spec"], ref["n"], maps=tfd_ref.layer_maps(rho, dx)))
        o[dx] = mt.crop_orders(mt.orders_tfd(f, ref["nq"], dx) / torch.as_tensor(e)[:, None, None, None], 2 * KEEP + 1)
        del ref
        torch.cuda.empty_cache()
    truth = ((4 * o[10] - o[20]) / 3)[None].cuda()
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // tc.DX, cm.LAMBDAS_NM)), 2 * KEEP + 1)
    co = tc.Coarse("cuda")
    net = tc.load_closure(ckpt)
    net0 = copy.deepcopy(net)
    r = rho.cuda()
    Ts = hb.full_subpixel(r, 6)
    err = lambda m: mt.rel_error(co.orders(tc.corrected_tensors(Ts, m(r, Ts))), truth, mask)[0]
    with torch.no_grad():
        e0 = err(net0).cpu().numpy()
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    hist = []
    for it in range(iters):
        loss = err(net).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 25 == 0 or it == iters - 1:
            hist.append((it, float(loss)))
            print(it, round(float(loss), 4), flush=True)
    with torch.no_grad():
        e1 = err(net).cpu().numpy()
        t00 = lambda m: co.orders(tc.corrected_tensors(Ts, m(r, Ts)))[0, :, 0, 0, 0].cpu().numpy()
        a0, a1 = t00(net0), t00(net)
    T = lambda z: (np.abs(z) ** 2 / cm.N_SIO2).round(4).tolist()
    rec = dict(pattern=name, lambdas=list(cm.LAMBDAS_NM), err_before=e0.round(4).tolist(), err_after=e1.round(4).tolist(),
               T_truth=T(truth[0, :, 0, 0, 0].cpu().numpy()), T_before=T(a0), T_after=T(a1), hist=hist)
    json.dump(rec, open(out, "w"), indent=1)
    print("lambda  T_truth  T_before  T_after | err_before  err_after")
    for i, l in enumerate(cm.LAMBDAS_NM):
        print(f"{l:6.1f}  {rec['T_truth'][i]:.4f}  {rec['T_before'][i]:.4f}  {rec['T_after'][i]:.4f} | {e0[i]:.3f}  {e1[i]:.3f}")
