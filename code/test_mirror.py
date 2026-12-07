"""Check the mirror augmentation against a direct TorchFDTD run of the mirrored pattern (20 nm)."""
import numpy as np
import torch

import common as cm
import gen_data as gd
import metrics as mt
import tfd_ref
from train_closure import mirror

if __name__ == "__main__":
    ref = tfd_ref.build(20)
    e_ref = gd.substrate_reference(ref)
    rho = cm.random_patterns(1, torch.Generator().manual_seed(0))["rho"]
    def orders(r):
        f, _ = tfd_ref.run(ref, tfd_ref.eps_array(ref["spec"], ref["n"], maps=tfd_ref.layer_maps(r, 20)))
        o = mt.orders_tfd(f, ref["nq"], 20) / torch.as_tensor(e_ref)[:, None, None, None]
        return mt.crop_orders(o, 25)
    o = orders(rho)
    mask = torch.as_tensor(mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 20, cm.LAMBDAS_NM)), 25).numpy())
    for fx, fy in ((1, 0), (0, 1), (1, 1)):
        rm, om = mirror(rho, o[None], fx, fy)
        od = orders(rm)
        print(fx, fy, "rel err of mirror relation:", np.round(mt.rel_error(om, od[None], mask).numpy(), 6))
