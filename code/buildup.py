"""Group delay built up through the depth of a D4 lens design (mechanism diagnostic), on the learned 60 nm grid: the
design truncated to its first k layers (the layers above replaced by silica) is solved for k = 0, step, ..., K, and its
normalized quarter exit field is saved as exit_quarter_60nm_k<k>.npz next to a copy of history.json in OUT, for
  python group_delay.py OUT 60 _k<k>
--flip solves the design upside down instead (one run, suffix _flip); --top keeps the last k layers (suffix _t<k>).
usage: python buildup.py CLOSURE.pt DESIGN_DIR OUT [--step 2] [--flip | --top]"""
import json
import os
import shutil
import sys
from pathlib import Path

CL, D, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
STEP = int(sys.argv[sys.argv.index("--step") + 1]) if "--step" in sys.argv else 2
H_ = json.load(open(D / "history.json"))
a = H_["args"]
os.environ["LH_PERIOD_NM"] = str(H_["L_nm"])
os.environ["LH_LAMBDAS_NM"] = a["lam"]
os.environ["LH_SIN_H"], os.environ["LH_SIN_T_FS"] = str(a["H"]), str(a["T_fs"])

import numpy as np   # noqa: E402
import torch         # noqa: E402

import sin as mat    # noqa: E402
mat.install(a["H"], a["T_fs"])
import common as cm  # noqa: E402
import d4_yee as d4  # noqa: E402
import dist_yee as dy  # noqa: E402
import train_sin as tt  # noqa: E402


def mirror_pad(x, h):
    x = torch.cat([x[..., :, :h].flip(-1), x, x[..., :, -h:].flip(-1)], -1)
    return torch.cat([x[..., :h, :].flip(-2), x, x[..., -h:, :].flip(-2)], -2)


if __name__ == "__main__":
    dev = "cuda"
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(D / "history.json", OUT / "history.json")
    co = tt.Coarse(dev)
    Nq = co.grid.n // 2
    cyq = d4.quarter_cy(co.cy, Nq)
    ar = json.load(open(CL.with_name("args.json")))
    net = tt.ClosureTiO2(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
    net.load_state_dict(torch.load(CL, map_location=dev))
    HCV = 3 * dy.HC
    rq = mirror_pad(torch.load(D / "design.pt")["quarter_binary"].to(dev).float(), HCV)   # (1, Z, Lq + 2 HCV, ...)
    K, zl = a["layers"], rq.shape[1] // a["layers"]
    act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
    c = slice(HCV // 3, HCV // 3 + Nq + 1)
    runs = [("_flip", rq.flip(1))] if "--flip" in sys.argv else []
    if not runs:
        for k in range(0, K + 1, STEP):
            r = rq.clone()
            if "--top" in sys.argv:                                        # the last k layers only
                r[:, :(K - k) * zl] = 0
            else:
                r[:, k * zl:] = 0
            runs.append((f"_t{k}" if "--top" in sys.argv else f"_k{k}", r))
    with torch.no_grad():
        for suf, rho in runs:
            Sx, Sy, Sz, OD, *W = tt.solver_inputs(co, net, rho)
            q = d4.run_quarter(cyq, Nq, *[t[..., c, c] for t in (Sx, Sy, Sz, OD)], [w[..., c, c] for w in W],
                               trace="auto", active=act)
            Ex = (q[0][:, 0] / co.e_ref[:, None, None]).cpu().numpy().astype(np.complex64)
            np.savez_compressed(OUT / f"exit_quarter_60nm{suf}.npz", Ex=Ex, lam_nm=np.array(cm.LAMBDAS_NM), dx_nm=60)
            print(suf, "saved", flush=True)
