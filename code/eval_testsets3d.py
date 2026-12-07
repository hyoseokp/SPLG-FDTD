"""Volumetric test structures: TorchFDTD 20 / 10 nm references (computed once, cached) and the errors of the
classical octant scheme, the learned closure and the Yee grids against the Richardson reference.
usage: LH_LAMBDAS_NM=... python eval_testsets3d.py TESTSET.npz CLOSURE.pt OUT.json REF_CACHE.npz"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import common as cm
import metrics as mt
import tfd_fast
import tfd_ref
import train3d as t3
import vol3d
from gen_data import GRIDS, KEEP, substrate_reference

if __name__ == "__main__":
    ts, ckpt, out, cache = np.load(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    names, rho = list(ts["names"]), torch.tensor(ts["rho"].astype(np.float32))
    if cache.exists():
        c = np.load(cache)
        o20, o10 = c["o20"], c["o10"]
    else:
        tfd_fast.enable()
        o = {dx: [] for dx in GRIDS}
        for dx in GRIDS:
            ref = tfd_ref.build(dx)
            e = substrate_reference(ref)
            for r in rho:
                maps = vol3d.reference_maps(r.cuda(), dx, ref["spec"]["z_nodes"])
                f, _ = tfd_ref.run(ref, tfd_ref.eps_array3d(ref["spec"], ref["n"], maps))
                oo = mt.orders_tfd(f, ref["nq"], dx) / torch.as_tensor(e)[:, None, None, None]
                o[dx].append(mt.crop_orders(oo, 2 * KEEP + 1).numpy().astype(np.complex64))
            del ref
            torch.cuda.empty_cache()
        o20, o10 = np.stack(o[20]), np.stack(o[10])
        np.savez(cache, o20=o20, o10=o10, names=np.array(names), lambdas=np.array(cm.LAMBDAS_NM))
    truth = torch.tensor((4 * o10 - o20) / 3)
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // t3.DX, cm.LAMBDAS_NM)), 2 * KEEP + 1).numpy()
    a = json.load(open(Path(ckpt).with_name("args.json")))
    net = t3.ClosureNet3D(a.get("width", 64), a.get("depth", 4)).cuda()
    net.load_state_dict(torch.load(ckpt, map_location="cuda"))
    co = t3.Coarse3D("cuda")
    res = t3.evaluate(co, net, rho, truth, mask, 2, "cuda")
    m = torch.as_tensor(mask)
    res["yee20"] = mt.rel_error(torch.tensor(o20), truth, m).numpy()
    res["yee10"] = mt.rel_error(torch.tensor(o10), truth, m).numpy()
    rec = dict(lambdas=list(cm.LAMBDAS_NM), names=names, **{k: {nm: v[i].round(4).tolist() for i, nm in enumerate(names)}
                                                             for k, v in res.items()},
               summary={k: dict(mean=float(v.mean()), max=float(v.max())) for k, v in res.items()})
    json.dump(rec, open(out, "w"), indent=1)
    print(f"{'structure':30s}" + "".join(f"{k[:10]:>12s}" for k in res))
    for i, nm in enumerate(names):
        print(f"{nm:30s}" + "".join(f"{float(v[i].mean()):12.4f}" for v in res.values()))
    for k, v in rec["summary"].items():
        print(f"{k:>22}: mean {v['mean']:.4f}  max {v['max']:.4f}")
