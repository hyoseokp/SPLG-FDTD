"""Verify a lens layout with TorchFDTD (20 nm, single domain, x-polarized), and score it with the coarse
models, all with the exact-orders focal figure of merit.
usage: python verify_lens.py DESIGN_DIR [CLOSURE.pt]"""
import json
import os
import sys
from pathlib import Path

D = Path(sys.argv[1])
H = json.load(open(D / "history.json"))
os.environ["LH_PERIOD_NM"] = str(H["L_nm"])               # before importing common

import numpy as np   # noqa: E402
import torch         # noqa: E402

import common as cm  # noqa: E402
import gen_data as gd  # noqa: E402
import cuda_yee as cu  # noqa: E402
import hodge_build as hb  # noqa: E402
import lens_eval as le  # noqa: E402
import tfd_ref       # noqa: E402
import yee3d_torch as yt  # noqa: E402

if __name__ == "__main__":
    a = H["args"]
    lam_idx = [cm.LAMBDAS_NM.index(int(v)) for v in a["lam"].split(",")]
    rho = torch.tensor(np.load(D / "rho_binary.npy").astype(np.float32))[None]
    L_um = H["L_nm"] * 1e-3
    out = dict(design=str(D), predicted_binary=H["binary_pred"])
    # (a) our fused CUDA Yee solver at 20 nm with the same diagonal subpixel convention (0.2% from TorchFDTD)
    g = yt.Grid(20, 0.99 / np.sqrt(3))
    sim = yt.Simulation(g, "cuda")
    cy = cu.CudaYee(sim, None, None)
    with torch.no_grad():
        Ts = hb.diagonal_subpixel(rho.cuda(), 2)
        E = cu.run(cy, yt.Hodge(Ts).plane_tensors(g))[0]
        gs = yt.Grid(20, 0.99 / np.sqrt(3), n_lat=8)
        cys = cu.CudaYee(yt.Simulation(gs, "cuda"), None, None)
        sub = yt.Hodge(torch.zeros(1, 4, 4, 8, 8, device="cuda"), eps_layer_uniform=cm.EPS_SIO2, eps_air=cm.EPS_SIO2)
        e_inc_c = cu.run(cys, sub.plane_tensors(gs))[0, :, 0].mean((-1, -2))
        out["yee20_cuda"] = le.lens_fom_native(E, 20, e_inc_c, lam_idx, a["diam_um"], a["focal_um"], L_um).cpu().tolist()
    del E, cy, sim
    torch.cuda.empty_cache()
    print("CUDA Yee 20 nm:", out["yee20_cuda"], flush=True)
    # (b) TorchFDTD at 20 nm (and 10 nm with --richardson), when it fits
    try:
        import metrics as mt
        import tfd_fast
        tfd_fast.enable()                                      # forward only: no adjoint boundary recording
        co = {}
        for dx in ((20, 10) if "--richardson" in sys.argv else (20,)):
            small = tfd_ref.build(dx, n_lat=8, nq=2)
            e_inc = torch.as_tensor(gd.substrate_reference(small))
            ref = tfd_ref.build(dx)
            f, _ = tfd_ref.run(ref, tfd_ref.eps_array(ref["spec"], ref["n"], maps=tfd_ref.layer_maps(rho, dx)))
            co[dx] = mt.orders_tfd(f, ref["nq"], dx) / e_inc[:, None, None, None]
            del f, ref
            torch.cuda.empty_cache()
            one = torch.ones_like(e_inc)
            out[f"torchfdtd_{dx}nm"] = le.fom_from_orders(co[dx], one, lam_idx, a["diam_um"], a["focal_um"], L_um).tolist()
            print(f"TorchFDTD {dx} nm:", out[f"torchfdtd_{dx}nm"], flush=True)
        if 10 in co:
            n20 = co[20].shape[-1]
            cr = (4 * mt.crop_orders(co[10], n20) - co[20]) / 3
            out["richardson_20_10"] = le.fom_from_orders(cr, torch.ones(cr.shape[0]), lam_idx, a["diam_um"], a["focal_um"], L_um).tolist()
    except Exception as e:
        out["torchfdtd_error"] = str(e)[:300]
    json.dump(out, open(D / "verify.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
