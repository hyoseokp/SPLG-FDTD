"""Full-wave verification of a volumetric lens layout with TorchFDTD (20 nm; with --richardson also 10 nm and their
Richardson combination), with the isolated-aperture focal figure of merit of design_lens3d.
usage: python verify_lens3d.py DESIGN_DIR [--richardson]"""
import json
import os
import sys
from pathlib import Path

D = Path(sys.argv[1])
H = json.load(open(D / "history.json"))
os.environ["LH_PERIOD_NM"] = str(H["L_nm"])
os.environ["LH_LAMBDAS_NM"] = H["args"]["lam"]

import numpy as np   # noqa: E402
import torch         # noqa: E402

import gen_data as gd  # noqa: E402
import lens_eval as le  # noqa: E402
import metrics as mt  # noqa: E402
import tfd_fast      # noqa: E402
import tfd_ref       # noqa: E402
import vol3d         # noqa: E402

if __name__ == "__main__":
    tfd_fast.enable()
    a = H["args"]
    rho_d = torch.tensor(np.load(D / "rho_binary.npy").astype(np.float32))
    levels = rho_d.shape[0]
    rho = rho_d.repeat_interleave(2, -1).repeat_interleave(2, -2).repeat_interleave(vol3d.NZV // levels, 0).cuda()
    L_um = H["L_nm"] * 1e-3
    li = list(range(len(a["lam"].split(","))))
    out = dict(design=str(D), predicted_binary=H["binary_pred"])
    co = {}
    for dx in ((20, 10) if "--richardson" in sys.argv else (20,)):
        small = tfd_ref.build(dx, n_lat=8, nq=2)
        e_inc = torch.as_tensor(gd.substrate_reference(small))
        ref = tfd_ref.build(dx)
        maps = vol3d.reference_maps_local(rho, dx, ref["spec"]["z_nodes"])
        f, _ = tfd_ref.run(ref, tfd_ref.eps_array3d(ref["spec"], ref["n"], maps))
        co[dx] = mt.orders_tfd(f, ref["nq"], dx) / e_inc[:, None, None, None]
        del f, ref, maps
        torch.cuda.empty_cache()
        out[f"torchfdtd_{dx}nm"] = le.fom_from_orders(co[dx], torch.ones(len(li)), li, a["diam_um"], a["focal_um"], L_um).tolist()
        print(f"TorchFDTD {dx} nm:", out[f"torchfdtd_{dx}nm"], flush=True)
    if 10 in co:
        cr = (4 * mt.crop_orders(co[10], co[20].shape[-1]) - co[20]) / 3
        out["richardson_20_10"] = le.fom_from_orders(cr, torch.ones(len(li)), li, a["diam_um"], a["focal_um"], L_um).tolist()
        print("Richardson:", out["richardson_20_10"], flush=True)
    json.dump(out, open(D / "verify.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
