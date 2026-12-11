"""Harmonic Ex through the 16-layer D = 10 um lens of Fig. 6 (runs_pod/highna_learned_h1920/lh19d10L16, the
learned arm): the learned 60 nm grid (paper closure, the design's model) and the 20 nm verification grid
(dispersion-optimized stencils and poles, as verify_lens_d4.py), both on one quarter of the cell with mirror ghosts
(d4_yee). The time loop is that of d4_yee._RunQuarter (forward only); added: the running DFT of Ex on the mirror plane
y = 0 (all node planes, x >= 0) at the chosen wavelengths. Normalized like verify_lens_d4.py (incident exit field of
an all-silica run; here on a laterally uniform 8 x 8 cell). Also stores the quarter exit-plane Ex at every design
wavelength (validation against the design log and exit_quarter_20nm.npz).
usage: python lens_fields.py [--grids 60,20] [--lam 450,550,650] [--out DIR]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE, ROOT = HERE.parent, HERE.parents[1]
sys.path.insert(0, str(CODE))
_d = sys.argv[sys.argv.index("--design") + 1] if "--design" in sys.argv else "highna_learned_h1920/lh19d10L16"
DES = ROOT / "runs_pod" / _d
H_ = json.load(open(DES / "history.json"))
A = H_["args"]
os.environ["LH_PERIOD_NM"] = str(H_["L_nm"])
os.environ["LH_LAMBDAS_NM"] = A["lam"]
os.environ["LH_SIN_H"], os.environ["LH_SIN_T_FS"] = str(A["H"]), str(A["T_fs"])
os.environ["LH_CLOSURE_TILE"] = "0"

ap = argparse.ArgumentParser()
ap.add_argument("--grids", default="60,20")
ap.add_argument("--design", default="highna_learned_h1920/lh19d10L16", help="design directory under runs_pod")
ap.add_argument("--name", default="D10L16", help="output name: lens_<name>_dx<dx>.npz")
ap.add_argument("--cpu-prep", action="store_true", help="fine-grid edge averages on the CPU (GPU memory)")
ap.add_argument("--lam", default="450,550,650")
ap.add_argument("--closure", default=str(ROOT / "runs_pod" / "closure_sin" / "closure.pt"))
ap.add_argument("--out", default=str(ROOT / "runs" / "field_figs"))
a = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import sin  # noqa: E402
sin.install(A["H"], A["T_fs"])
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import d4_yee as d4  # noqa: E402
import dist_yee as dy  # noqa: E402
import lens_eval as le  # noqa: E402
import train_sin as tt  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev = "cuda"
GH = d4.GH
LAMS = list(cm.LAMBDAS_NM)
SEL = [int(np.argmin(np.abs(np.array(LAMS) - float(v)))) for v in a.lam.split(",")]


def mirror_pad(x, h):
    x = torch.cat([x[..., :, :h].flip(-1), x, x[..., :, -h:].flip(-1)], -1)
    return torch.cat([x[..., :h, :].flip(-2), x, x[..., -h:, :].flip(-2)], -2)


def run_quarter_xz(cy, g, Nq, S, OD, W, active):
    """Forward quarter run. Returns exit DFT (1, F, 2, Nq+1, Nq+1) complex and the DFT of Ex on y = 0 at the SEL
    wavelengths, (len(SEL), P, Nq + 1) complex (x index i: x = (i + 1/2) dx from the axis)."""
    pad = lambda t: None if t is None else F.pad(t, (GH, GH, GH, GH)).contiguous()
    S = [pad(t) for t in S]
    W = [pad(t) for t in W]
    OD = pad(OD)
    d4.fill_inputs(cy, Nq, S, W, OD)
    cy.active = None if active is None else (max(int(active[0]), 0), min(int(active[1]), g.nz))
    comm = d4.MirrorComm(cy, Nq)
    st, buf = cy.new_state(1), cy.buffers(1)
    Fn = cy.dft.shape[1]
    acc = torch.zeros((1, Fn, 2, 2, cy.ny, cy.nx), device=dev, dtype=cy.dtype)
    sel = torch.tensor(SEL, device=dev)
    xz = torch.zeros((2, len(SEL), g.nz + 1, Nq + 1), device=dev, dtype=cy.dtype)
    for n in range(g.steps):
        comm.drive([cy.step_gen(st, n, S, None, "x", acc, buf, OD=OD, W=W)])
        w = cy.dft[n].index_select(0, sel)                                   # (len(SEL), 2)
        e = st["Ex"][0, :, GH, GH:GH + Nq + 1]                               # (P, Nq + 1), row y = 0
        xz[0].add_(w[:, 0, None, None] * e[None])
        xz[1].add_(w[:, 1, None, None] * e[None])
    torch.cuda.synchronize()
    q = acc[..., GH:GH + Nq + 1, GH:GH + Nq + 1]
    return torch.complex(q[:, :, 0], q[:, :, 1]), torch.complex(xz[0], xz[1])


def e_inc_small(dx, fit, coef):
    """Incident exit field of an all-silica run on a laterally uniform 8 x 8 cell (F,) complex."""
    g = yt.Grid(dx, fit["dt"], n_lat=8)
    cy = cu.CudaYee(yt.Simulation(g, dev), fit["k0"], fit["n0"])
    cy.set_poles(coef, fit["m"])
    P, n = g.nz + 1, 8
    s = (1 / cm.EPS_SIO2) ** 0.5
    S = [torch.full((1, p, n, n), s, device=dev) for p in (P, P, P - 1)]
    W = [torch.zeros((1, p, n, n), device=dev) for p in (P, P, P - 1)]
    OD = torch.zeros((1, P, 12, n, n), device=dev) if dx == 60 else None
    st, buf = cy.new_state(1), cy.buffers(1)
    acc = torch.zeros((1, cy.dft.shape[1], 2, 2, n, n), device=dev)
    for k in range(g.steps):
        cy.step(st, k, S, None, "x", acc, buf, OD=OD, W=W)
    return torch.complex(acc[0, :, 0, 0], acc[0, :, 1, 0]).mean((-1, -2))


def main():
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rq = torch.load(DES / "design.pt")["quarter_binary"].to(dev).float()            # (1, Z, Lq, Lq)
    L_um = H_["L_nm"] * 1e-3
    li = list(range(len(LAMS)))
    for dx in [int(v) for v in a.grids.split(",")]:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        if dx == 60:
            co = tt.Coarse(dev)                                                     # full-cell e_ref first
            g = co.grid
            N = g.n
            Nq = N // 2
            cy = d4.quarter_cy(co.cy, Nq)
            ar = json.load(open(Path(a.closure).with_name("args.json")))
            net = tt.ClosureSiN(ar.get("width", 64), ar.get("depth", 4)).to(dev).eval()
            net.load_state_dict(torch.load(a.closure, map_location=dev))
            if A.get("no_closure"):                                               # classical-arm design: its own model
                net = None
            HCV = 3 * dy.HC
            with torch.no_grad():
                rho = mirror_pad(rq, HCV)
                Sx, Sy, Sz, OD, *W = tt.solver_inputs(co, net, rho)
            c = slice(HCV // 3, HCV // 3 + Nq + 1)
            crop = lambda t: t[..., c, c].contiguous()
            S, OD, W = [crop(t) for t in (Sx, Sy, Sz)], crop(OD), [crop(w) for w in W]
            del Sx, Sy, Sz, net
            active = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
            e_inc = co.e_ref
        else:
            fit = json.load(open(CODE / "k0n0_fine_sin.json"))[str(dx)]
            g = yt.Grid(dx, fit["dt"])
            N = g.n
            Nq = N // 2
            cy = d4.quarter_cy(cu.CudaYee(yt.Simulation(g, dev), fit["k0"], fit["n0"]), Nq)
            ei, coef, _ = sin.fit_poles(dx, g.courant)
            cy.set_poles(coef, fit["m"])
            HV, per = 4, 20 // dx
            crop_ = slice(HV * per, HV * per + Nq + 1)
            with torch.no_grad():
                src = rq[0].cpu() if a.cpu_prep else rq[0]
                eps, Wf = sin.reference_edges(mirror_pad(src, HV), dx, ei)
                S = [(1 / e)[None].sqrt()[..., crop_, crop_].contiguous().to(dev) for e in eps]
                W = [w[None][..., crop_, crop_].contiguous().to(dev) for w in Wf]
            del eps, Wf
            OD = None
            k0, k1 = g.spec["k_slab"]
            active = (k0 - 3, k1 + 3)
            e_inc = None
        torch.cuda.empty_cache()
        t1 = time.time()
        with torch.no_grad():
            Eq, xz = run_quarter_xz(cy, g, Nq, S, OD, W, active)
        t_run = time.time() - t1
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        del S, W, OD
        torch.cuda.empty_cache()
        if e_inc is None:
            with torch.no_grad():
                e_inc = e_inc_small(dx, fit, coef)
        e_inc = e_inc.to(Eq.dtype)
        E = d4.unfold_exit(Eq)[0]
        cc = le.orders(E, dx * 1e-3, L_um) / e_inc[:, None, None, None]
        fom = le.fom_from_orders(cc, torch.ones(len(li), device=dev), li, A["diam_um"], A["focal_um"], L_um).cpu().numpy()
        val = {}
        if dx == 60:
            val["fom_vs_design_binary_eval_maxabs"] = float(np.abs(fom - np.array(H_["best_binary"]["per_lambda"])).max())
        else:
            z = np.load(DES / f"exit_quarter_{dx}nm.npz")
            mine = (Eq[0, :, 0] / e_inc[:, None, None]).cpu().numpy()
            val[f"exit_vs_stored_{dx}nm_maxrel"] = float(np.abs(mine - z["Ex"]).max() / np.abs(z["Ex"]).max())
            vj = json.load(open(DES / "verify.json"))
            val[f"fom_vs_verify_{dx}nm_maxabs"] = float(np.abs(fom - np.array(vj[f"yee{dx}"])).max())
        rec = dict(dx=dx, lam_nm=np.array([LAMS[i] for i in SEL]), xz=(xz / e_inc[SEL][:, None, None]).cpu().numpy().astype(np.complex64),
                   exit_quarter=(Eq[0, :, 0] / e_inc[:, None, None]).cpu().numpy().astype(np.complex64), lam_all=np.array(LAMS),
                   fom=fom, z_nodes=g.spec["z_nodes"], k_slab=np.array(g.spec["k_slab"]), k_air=g.spec["k_air"],
                   k_mon=g.spec["k_mon"], pml=g.spec["pml"], Nq=Nq, L_nm=H_["L_nm"], diam_um=A["diam_um"],
                   focal_um=A["focal_um"], H_nm=A["H"], top_nm=cm.LAYER_NM, design=str(DES),
                   arm="classical" if A.get("no_closure") else "learned")
        info = dict(dx=dx, Nq=Nq, nz=g.nz, steps=g.steps, cells_quarter=int((Nq + 1 + 2 * GH) ** 2 * (g.nz + 1)),
                    seconds_total=time.time() - t0, seconds_main_run=t_run, peak_gib=peak,
                    gpu=torch.cuda.get_device_name(0), validation=val, fom_min=float(fom.min()), fom_mean=float(fom.mean()))
        rec["info"] = json.dumps(info)
        np.savez_compressed(out / f"lens_{a.name}_dx{dx}.npz", **rec)
        print(json.dumps(info), flush=True)
        del cy, Eq, xz
        if dx == 60:
            del co
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
