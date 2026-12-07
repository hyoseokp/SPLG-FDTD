"""Full-wave check of a D4 layered lens (design_lens_d4) on one quarter of the cell: plain Yee at 20 nm (and with
--richardson also 10 nm and their Richardson combination) with the explicit poles of the material, edge
permittivities from the 20 nm voxels, mirror ghosts (d4_yee); same isolated-aperture focal figure of merit.
--full also runs the 20 nm check on the whole cell (validation of the quarter reference).
--T-fs T overrides the time window of the design (e.g. twice it, to show the result does not hinge on truncated
long-lived resonances); its outputs get the suffix _T<T>.
SiN references use the dispersion-optimized stencils and pole coupling of k0n0_fine_sin.json (as gen_data_sin.py;
--plain: plain Yee at Courant 0.99 / sqrt 3); TiO2 references are plain.
--save-ey also stores the quarter Ey in exit_quarter_<dx>nm.npz (for vector_efficiency.py).
usage: python verify_lens_d4.py DESIGN_DIR [--richardson] [--full] [--T-fs T] [--plain] [--save-ey]"""
import importlib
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

mat = importlib.import_module("tio2" if a["material"] == "tio2" else "sin")
T_FS = float(sys.argv[sys.argv.index("--T-fs") + 1]) if "--T-fs" in sys.argv else a["T_fs"]
SUF = f"_T{T_FS:g}" if "--T-fs" in sys.argv else ""
mat.install(a["H"], T_FS)
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import d4_yee as d4  # noqa: E402
import lens_eval as le  # noqa: E402
import yee3d_torch as yt  # noqa: E402

HV = 4                                                                  # voxel halo of the edge averages


def ref_edges(vox, dx, ei):
    """Per-edge eps_inf and pole weights of the reference grid (the TiO2 module also takes the layer height)."""
    return mat.reference_edges(vox, dx, ei) if a["material"] == "sin" else mat.reference_edges(vox, dx, a["H"], ei)


def mirror_pad(x, h):
    x = torch.cat([x[..., :, :h].flip(-1), x, x[..., :, -h:].flip(-1)], -1)
    return torch.cat([x[..., :h, :].flip(-2), x, x[..., -h:, :].flip(-2)], -2)


if __name__ == "__main__":
    dev = "cuda"
    rq = torch.load(D / "design.pt")["quarter_binary"].to(dev).float()[0]     # (Z, Lq, Lq) quarter voxels
    L_um = H_["L_nm"] * 1e-3
    li = list(range(len(cm.LAMBDAS_NM)))
    out = dict(design=str(D))
    co = {}
    for dx in ((20, 10) if "--richardson" in sys.argv else (20,)):
        fit = None if (a["material"] != "sin" or "--plain" in sys.argv) else             json.load(open(Path(__file__).with_name("k0n0_fine_sin.json")))[str(dx)]
        g = yt.Grid(dx, 0.99 / np.sqrt(3) if fit is None else fit["dt"])
        Nf = g.n
        Nq = Nf // 2
        k0n0 = (None, None) if fit is None else (fit["k0"], fit["n0"])
        cy = d4.quarter_cy(cu.CudaYee(yt.Simulation(g, dev), *k0n0), Nq)
        ei, coef, _ = mat.fit_poles(dx, g.courant)
        cy.set_poles(coef, None if fit is None else fit["m"])
        k0, k1 = g.spec["k_slab"]
        act = (k0 - 3, k1 + 3)
        per = 20 // dx                                                         # fine cells per voxel
        crop = slice(HV * per, HV * per + Nq + 1)
        with torch.no_grad():
            runs, qx = [], []
            for vox in (rq, torch.zeros_like(rq)):
                eps, W = ref_edges(mirror_pad(vox, HV), dx, ei)
                if vox is not rq:                                              # all-substrate normalization
                    eps = [torch.full_like(e, cm.EPS_SIO2) for e in eps]
                S = [(1 / e)[None].sqrt()[..., crop, crop].contiguous() for e in eps]
                Wq = [w[None][..., crop, crop].contiguous() for w in W]
                q = d4.run_quarter(cy, Nq, *S, None, Wq, trace="cpu", active=act)
                runs.append(d4.unfold_exit(q)[0])
                qx.append(q[0])                                                # quarter Ex, Ey (F, 2, Nq+1, Nq+1)
        e_inc = runs[1][:, 0].mean((-1, -2))
        ey = dict(Ey=(qx[0][:, 1] / e_inc[:, None, None]).cpu().numpy().astype(np.complex64)) if "--save-ey" in sys.argv else {}
        np.savez_compressed(D / f"exit_quarter_{dx}nm{SUF}.npz", Ex=(qx[0][:, 0] / e_inc[:, None, None]).cpu().numpy().astype(np.complex64),
                            lam_nm=np.array(cm.LAMBDAS_NM), dx_nm=dx, **ey)    # normalized exit field for the group delay
        co[dx] = le.orders(runs[0], dx * 1e-3, L_um) / e_inc[:, None, None, None]
        out[f"yee{dx}"] = le.fom_from_orders(co[dx], torch.ones(len(li), device=dev), li, a["diam_um"], a["focal_um"], L_um).tolist()
        print(f"Yee {dx} nm + poles (quarter):", [round(v, 4) for v in out[f"yee{dx}"]], flush=True)
        if "--full" in sys.argv and dx == 20:                                   # the same check on the whole cell
            full = torch.cat([rq.flip(-1), rq], -1)
            full = torch.cat([full.flip(-2), full], -2)
            cyf = cu.CudaYee(yt.Simulation(g, dev), *k0n0)
            cyf.set_poles(coef, None if fit is None else fit["m"])
            with torch.no_grad():
                rr = []
                for vox in (full, torch.zeros_like(full)):
                    eps, W = ref_edges(vox, dx, ei)
                    if vox is not full:
                        eps = [torch.full_like(e, cm.EPS_SIO2) for e in eps]
                    rr.append(cu.run_edges(cyf, *[(1 / e)[None] for e in eps], W=[w[None] for w in W], active=act)[0])
            cf = le.orders(rr[0], dx * 1e-3, L_um) / rr[1][:, 0].mean((-1, -2))[:, None, None, None]
            out["yee20_full"] = le.fom_from_orders(cf, torch.ones(len(li), device=dev), li, a["diam_um"], a["focal_um"], L_um).tolist()
            print("Yee 20 nm + poles (full cell):", [round(v, 4) for v in out["yee20_full"]], flush=True)
            del cyf
        del cy, runs
        torch.cuda.empty_cache()
    if 10 in co:
        n20 = co[20].shape[-1]
        idx = torch.tensor(np.r_[0:(n20 + 1) // 2, co[10].shape[-1] - n20 // 2:co[10].shape[-1]], device=dev)
        cr = (4 * co[10].index_select(-1, idx).index_select(-2, idx) - co[20]) / 3
        out["richardson_20_10"] = le.fom_from_orders(cr, torch.ones(len(li), device=dev), li, a["diam_um"], a["focal_um"], L_um).tolist()
        print("Richardson:", [round(v, 4) for v in out["richardson_20_10"]], flush=True)
    out["T_fs"] = T_FS
    out["references"] = "plain" if (a["material"] != "sin" or "--plain" in sys.argv) else "corrected"
    json.dump(out, open(D / f"verify{SUF}.json", "w"), indent=1)
