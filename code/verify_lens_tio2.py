"""Full-wave check of a volumetric TiO2 lens layout with the physics of the production design: Yee at 20 nm (and with
--richardson also 10 nm and their Richardson combination), aligned 20 nm voxels, the explicit two-pole TiO2 fitted
per grid; same isolated-aperture focal figure of merit as design_lens_tio2.
usage: python verify_lens_tio2.py DESIGN_DIR [--richardson]"""
import json
import os
import sys
from pathlib import Path

D = Path(sys.argv[1])
H_ = json.load(open(D / "history.json"))
a = H_["args"]
os.environ["LH_PERIOD_NM"] = str(H_["L_nm"])
os.environ["LH_LAMBDAS_NM"] = a["lam"]

import numpy as np   # noqa: E402
import torch         # noqa: E402

import tio2          # noqa: E402
tio2.install(a["H"], a["T_fs"])
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import lens_eval as le  # noqa: E402
import yee3d_torch as yt  # noqa: E402

if __name__ == "__main__":
    dev = "cuda"
    rho = torch.tensor(np.load(D / "rho_binary.npy").astype(np.float32), device=dev)
    L_um = H_["L_nm"] * 1e-3
    li = list(range(len(cm.LAMBDAS_NM)))
    out = dict(design=str(D), predicted_binary=H_["binary_pred"])
    co = {}
    for dx in ((20, 10) if "--richardson" in sys.argv else (20,)):
        g = yt.Grid(dx, 0.99 / np.sqrt(3))
        cy = cu.CudaYee(yt.Simulation(g, dev), None, None)
        ei, coef, _ = tio2.fit_poles(dx, g.courant)
        cy.set_poles(coef)
        k0, k1 = g.spec["k_slab"]
        with torch.no_grad():
            runs = []
            for r in (rho, torch.zeros_like(rho)):
                eps, W = tio2.reference_edges(r, dx, a["H"], ei)
                if r is not rho:
                    eps = [torch.full_like(e, cm.EPS_SIO2) for e in eps]
                runs.append(cu.run_edges(cy, *[(1 / e)[None] for e in eps], W=[w[None] for w in W], active=(k0 - 3, k1 + 3))[0])
        e_inc = runs[1][:, 0].mean((-1, -2))
        co[dx] = le.orders(runs[0], dx * 1e-3, L_um) / e_inc[:, None, None, None]
        out[f"yee{dx}"] = le.fom_from_orders(co[dx], torch.ones(len(li), device=dev), li, a["diam_um"], a["focal_um"], L_um).tolist()
        print(f"Yee {dx} nm + poles:", [round(v, 4) for v in out[f"yee{dx}"]], flush=True)
        del cy, runs
        torch.cuda.empty_cache()
    if 10 in co:
        n20 = co[20].shape[-1]
        idx = torch.tensor(np.r_[0:(n20 + 1) // 2, co[10].shape[-1] - n20 // 2:co[10].shape[-1]], device=dev)
        c10 = co[10].index_select(-1, idx).index_select(-2, idx)
        cr = (4 * c10 - co[20]) / 3
        out["richardson_20_10"] = le.fom_from_orders(cr, torch.ones(len(li), device=dev), li, a["diam_um"], a["focal_um"], L_um).tolist()
        print("Richardson:", [round(v, 4) for v in out["richardson_20_10"]], flush=True)
    json.dump(out, open(D / "verify.json", "w"), indent=1)
