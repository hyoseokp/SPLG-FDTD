"""Cost of the SiN problem on one GPU: a stack of height H in silica (cladding 600 nm, air above), periodic width L, one
broadband run over T_fs with the exit-plane transform at 51 wavelengths. TorchFDTD at 20 nm (non-dispersive, uniform
layer, forward only: its fastest path), our CUDA solver at 20 nm with the dispersion-optimized stencils and poles (the
reference physics, forward and gradient by reverse reconstruction), and the 60 nm scheme, classical and learned (forward and
gradient, the classical tensors and the closure included). Random binary voxels, full cell.
usage: python bench_sin.py CLOSURE.pt H_NM T_FS 9.6,19.2 [60nm-only widths] (env LH_BENCH_SKIP=tfd20,yee20)"""
import importlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

ckpt, H, T_fs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
widths = [float(v) for v in sys.argv[4].split(",")]
coarse_only = [float(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else []
skip = set(os.environ.get("LH_BENCH_SKIP", "").split(","))
os.environ.setdefault("LH_LAMBDAS_NM", ",".join(str(v) for v in range(420, 671, 5)))
os.environ["LH_SIN_H"], os.environ["LH_SIN_T_FS"] = str(H), str(T_fs)
import sin  # noqa: E402

out_json = f"bench_sin_H{H}.json"
dev = "cuda"
FINE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "k0n0_fine_sin.json")))


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30


def setup(L_um):
    os.environ["LH_PERIOD_NM"] = str(int(round(L_um * 1000)))
    import common as cm
    importlib.reload(cm)
    sin.install(H, T_fs)
    for m in ("tfd_ref", "yee3d_torch", "engine", "cuda_yee", "metrics", "train_closure", "train_sin"):
        if m in sys.modules:
            importlib.reload(sys.modules[m])
    return cm


rows = []
for L in widths + coarse_only:
    cm = setup(L)
    from engine import cu
    import train_sin as tt
    import yee3d_torch as yt
    row = dict(L_um=L, H_nm=H, T_fs=T_fs, wavelengths=len(cm.LAMBDAS_NM))
    n20 = int(round(L * 1000 / 20))
    rho = (torch.rand(H // 20, n20, n20, generator=torch.Generator().manual_seed(0)) > 0.5).float()
    if L not in coarse_only:
        try:
            assert "tfd20" not in skip, "skipped"
            import tfd_fast
            import tfd_ref
            tfd_fast.enable()
            ref = tfd_ref.build(20, nq=2)
            eps = tfd_ref.eps_array(ref["spec"], ref["n"], eps_layer=float(sin.n_sin(540) ** 2))
            tfd_ref.run(ref, eps)
            _, t, mem = timed(lambda: tfd_ref.run(ref, eps))
            row.update(tfd20_forward_s=t, tfd20_peak_gib=mem, tfd20_cells=ref["n"] ** 2 * ref["spec"]["nz"], tfd20_steps=ref["steps"])
            del ref, eps
        except Exception as e:
            row.update(tfd20_error=str(e)[:200])
        torch.cuda.empty_cache()
        try:
            assert "yee20" not in skip, "skipped"
            fit = FINE["20"]
            g = yt.Grid(20, fit["dt"])
            cy = cu.CudaYee(yt.Simulation(g, dev), fit["k0"], fit["n0"])
            ei, coef, _ = sin.fit_poles(20, g.courant)
            cy.set_poles(coef, fit["m"])
            epsd, W = sin.reference_edges(rho.to(dev), 20, ei)
            iv = [1 / e for e in epsd]
            W = [w[None] for w in W]
            k0, k1 = g.spec["k_slab"]
            act20 = (k0 - 3, k1 + 3)
            with torch.no_grad():
                _, t, mem = timed(lambda: cu.run_edges(cy, *[x[None] for x in iv], W=W, active=act20))
            row.update(yee20_forward_s=t, yee20_forward_gib=mem, yee20_cells=g.n ** 2 * g.nz, yee20_steps=g.steps)
            Ig = [x[None].clone().requires_grad_(True) for x in iv]
            Wg = [w.clone().requires_grad_(True) for w in W]
            S = [x.sqrt() for x in Ig]
            print(json.dumps(row), flush=True)
            _, t, mem = timed(lambda: cu.run_planes(cy, S[0], S[1], S[2], None, None, W=Wg, reverse="auto", trace="auto", active=act20, segments=4).abs().sum().backward())
            row.update(yee20_gradient_s=t, yee20_gradient_gib=mem, yee20_gradient_segments=4)
            del cy, iv, Ig, Wg, S, W, epsd
        except Exception as e:
            row.update(yee20_error=str(e)[:300])
        torch.cuda.empty_cache()
    for arm in ("classical", "learned"):
        try:
            co = tt.Coarse(dev)
            act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)
            net = None
            if arm == "learned":
                ar = json.load(open(os.path.join(os.path.dirname(ckpt), "args.json")))
                net = tt.ClosureSiN(ar.get("width", 64), ar.get("depth", 4)).to(dev)
                net.load_state_dict(torch.load(ckpt, map_location=dev))
                for p_ in net.parameters():
                    p_.requires_grad_(False)
            r = rho[None].to(dev)

            def fwd():
                with torch.no_grad():
                    Sx, Sy, Sz, OD, *W_ = tt.solver_inputs(co, net, r)
                    return cu.run_planes(co.cy, Sx, Sy, Sz, None, OD, W=W_, active=act).abs().sum()
            fwd()
            _, t, mem = timed(fwd)
            row.update({f"{arm}60_forward_s": t, f"{arm}60_forward_gib": mem, "cells60": co.grid.n ** 2 * co.grid.nz, "steps60": co.grid.steps})

            def grad():
                rg = r.clone().requires_grad_(True)
                Sx, Sy, Sz, OD, *W_ = checkpoint(tt.solver_inputs, co, net, rg, use_reentrant=False)
                cu.run_planes(co.cy, Sx, Sy, Sz, None, OD, W=W_, reverse="auto", trace="auto", active=act).abs().sum().backward()
            grad()
            _, t, mem = timed(grad)
            row.update({f"{arm}60_gradient_s": t, f"{arm}60_gradient_gib": mem})
            del co, net
        except Exception as e:
            row.update({f"{arm}60_error": str(e)[:300]})
        torch.cuda.empty_cache()
    rows.append(row)
    json.dump(dict(gpu=torch.cuda.get_device_name(0), rows=rows), open(out_json, "w"), indent=1)
    print(json.dumps(row), flush=True)
