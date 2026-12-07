"""Relative focal intensity of a saved binary D4 lens design on the learned 60 nm grid under a changed simulation setup: lateral margin
(the layout is cropped or padded with silica), source and monitor gaps, CPML thickness, time window. One setup per call, since the layout
is installed at import. Prints the mean, minimum and soft minimum over the design wavelengths.
usage: python eval_design.py CLOSURE.pt DESIGN_DIR [--margin-um M] [--src-gap-nm S] [--mon-gap-nm G] [--pml-nm P] [--T-fs T]"""
import argparse
import json
import math
import os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("closure")
ap.add_argument("design")
ap.add_argument("--margin-um", type=float, default=None)
ap.add_argument("--src-gap-nm", type=int, default=480)
ap.add_argument("--mon-gap-nm", type=int, default=480)
ap.add_argument("--pml-nm", type=int, default=480)
ap.add_argument("--T-fs", type=float, default=None)
ap.add_argument("--no-closure", action="store_true")
o = ap.parse_args()
D = Path(o.design)
H_ = json.load(open(D / "history.json"))
a = H_["args"]
margin = a["margin_um"] if o.margin_um is None else o.margin_um
L_nm = int(math.ceil((a["diam_um"] + 2 * margin) * 1000 / 120)) * 120
os.environ["LH_PERIOD_NM"] = str(L_nm)
os.environ["LH_LAMBDAS_NM"] = a["lam"]
T_fs = a["T_fs"] if o.T_fs is None else o.T_fs
os.environ["LH_SIN_H"], os.environ["LH_SIN_T_FS"] = str(a["H"]), str(T_fs)
os.environ["LH_SIN_SRC_GAP"], os.environ["LH_SIN_MON_GAP"], os.environ["LH_SIN_PML"] = str(o.src_gap_nm), str(o.mon_gap_nm), str(o.pml_nm)

import torch  # noqa: E402

import sin as mat  # noqa: E402
mat.install(a["H"], T_fs)
import common as cm  # noqa: E402
import d4_yee as d4  # noqa: E402
import dist_yee as dy  # noqa: E402
import lens_eval as le  # noqa: E402
import train_sin as tt  # noqa: E402

if o.mon_gap_nm != 480:
    le.PUPIL_GAP_UM = 0.48                                                    # the pupil stays 480 nm above the cladding


def mirror_pad(x, h):
    x = torch.cat([x[..., :, :h].flip(-1), x, x[..., :, -h:].flip(-1)], -1)
    return torch.cat([x[..., :h, :].flip(-2), x, x[..., -h:, :].flip(-2)], -2)


if __name__ == "__main__":
    dev = "cuda"
    co = tt.Coarse(dev)
    Nq = co.grid.n // 2
    cyq = d4.quarter_cy(co.cy, Nq)
    net = None
    if not o.no_closure:
        ar = json.load(open(Path(o.closure).with_name("args.json")))
        net = tt.ClosureTiO2(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
        net.load_state_dict(torch.load(o.closure, map_location=dev))
    HCV = 3 * dy.HC
    q = torch.load(D / "design.pt")["quarter_binary"].to(dev).float()          # (1, Z, Lq, Lq), lens axis at index 0
    Lq = L_nm // 40
    if q.shape[-1] >= Lq:                                                      # only silica lies outside the lens disk
        r = (torch.arange(q.shape[-1], device=dev) + 0.5) * 0.02
        assert Lq * 0.02 >= a["diam_um"] / 2 and float(q[..., Lq:, :].sum() + q[..., :, Lq:].sum()) == 0
        q = q[..., :Lq, :Lq]
    else:
        q = torch.nn.functional.pad(q, (0, Lq - q.shape[-1], 0, Lq - q.shape[-2]))
    rho = mirror_pad(q, HCV)
    act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
    c = slice(HCV // 3, HCV // 3 + Nq + 1)
    L_um = L_nm * 1e-3
    li = list(range(len(cm.LAMBDAS_NM)))
    with torch.no_grad():
        Sx, Sy, Sz, OD, *W = tt.solver_inputs(co, net, rho)
        Eq = d4.run_quarter(cyq, Nq, *[t[..., c, c] for t in (Sx, Sy, Sz, OD)], [w[..., c, c] for w in W], trace="auto", active=act)[0]
        E = d4.unfold_exit(Eq[None])[0]
        cc = le.orders(E, 0.06, L_um) / co.e_ref[:, None, None, None]
        f = le.fom_from_orders(cc, torch.ones(len(li), device=dev), li, a["diam_um"], a["focal_um"], L_um)
    sm = float(-torch.logsumexp(-f / 0.02, 0) * 0.02)
    print(json.dumps(dict(margin_um=margin, L_nm=L_nm, src=o.src_gap_nm, mon=o.mon_gap_nm, pml=o.pml_nm, T_fs=T_fs, planes=co.P, cells=int(co.P * Nq * Nq),
                          mean=round(float(f.mean()), 4), min=round(float(f.min()), 4), softmin=round(sm, 4),
                          per_lambda=[round(float(v), 4) for v in f])), flush=True)
