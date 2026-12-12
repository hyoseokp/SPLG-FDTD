"""Cost of a volumetric TiO2 lens slab (height H, 20 nm voxels) on one GPU: TorchFDTD at 20 nm (non-dispersive
TiO2, forward), our CUDA Yee at 20 nm with the Lorentz poles (the physics of the production design, forward and
gradient with the reverse reconstruction) and the learned 60 nm scheme (dispersion operators, octant closure, poles
with the coupling M, kernels on the active planes; forward and gradient with the reverse reconstruction). Same
physical time window for all.
Learned forward time includes the classical tensors and the closure (l60_solver_forward_s: solver only); the closure
weights are frozen as in the design; the gradient record goes to the GPU when it fits (trace="auto").
usage: LH_LAMBDAS_NM=420,450,...,670 [LH_BENCH_SKIP=yee20] python bench3d.py CLOSURE_TIO2.pt H_NM T_FS 4.8,9.6,19.2
       [60nm-only widths]"""
import importlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import tio2

ckpt, H, T_fs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
widths = [float(v) for v in sys.argv[4].split(",")]
coarse_only = [float(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else []
skip = set(os.environ.get("LH_BENCH_SKIP", "").split(","))           # e.g. "yee20": parts not to run
out_json = f"../paper/figdata/bench3d_H{H}_L{'-'.join(f'{v:g}' for v in widths + coarse_only)}.json"
dev = "cuda"


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30


def setup(L_um):
    os.environ["LH_PERIOD_NM"] = str(int(round(L_um * 1000)))
    os.environ["LH_TIO2_H"], os.environ["LH_TIO2_T_FS"] = str(H), str(T_fs)
    import common as cm
    importlib.reload(cm)
    tio2.install(H, T_fs)
    for m in ("tfd_ref", "yee3d_torch", "engine", "cuda_yee", "metrics", "train_closure", "train3d", "train_tio2"):
        if m in sys.modules:
            importlib.reload(sys.modules[m])
    return cm


rows = []
for L in widths + coarse_only:
    cm = setup(L)
    from engine import cu
    import train_tio2 as tt
    import yee3d_torch as yt
    row = dict(L_um=L, H_nm=H, T_fs=T_fs)
    n20 = int(round(L * 1000 / 20))
    rho = (torch.rand(H // 20, n20, n20, generator=torch.Generator().manual_seed(0)) > 0.5).float()
    if L not in coarse_only:
        # TorchFDTD 20 nm, non-dispersive TiO2 (eps at 540 nm), forward only
        try:
            assert "tfd20" not in skip, "skipped"
            import tfd_fast
            import tfd_ref
            tfd_fast.enable()
            ref = tfd_ref.build(20, nq=2)
            eps = tfd_ref.eps_array(ref["spec"], ref["n"], eps_layer=float(tio2.n_sellmeier(540) ** 2))
            tfd_ref.run(ref, eps)
            _, t, mem = timed(lambda: tfd_ref.run(ref, eps))
            row.update(tfd20_forward_s=t, tfd20_peak_gib=mem, cells20=ref["n"] ** 2 * ref["spec"]["nz"], steps20=ref["steps"])
            del ref, eps
        except Exception as e:
            row.update(tfd20_error=str(e)[:200])
        torch.cuda.empty_cache()
        # our CUDA Yee 20 nm + poles (production physics): forward and gradient (reverse reconstruction)
        try:
            assert "yee20" not in skip, "skipped"
            g = yt.Grid(20, 0.99 / np.sqrt(3))
            cy = cu.CudaYee(yt.Simulation(g, dev), None, None)
            ei, coef, _ = tio2.fit_poles(20, g.courant)
            cy.set_poles(coef)
            epsd, W = tio2.reference_edges(rho.to(dev), 20, H, ei)
            T3 = tio2.octants_diag(*[1 / e for e in epsd])[None]
            W = [w[None] for w in W]
            k0, k1 = g.spec["k_slab"]
            act20 = (k0 - 3, k1 + 3)                                # poles and couplings on the slab planes only
            with torch.no_grad():
                cu.run(cy, T3, W=W, active=act20)
            _, t, mem = timed(lambda: cu.run(cy, T3, W=W, active=act20).abs().sum())
            row.update(yee20_forward_s=t, yee20_forward_gib=mem)
            Tg = T3.clone().requires_grad_(True)
            Wg = [w.clone().requires_grad_(True) for w in W]
            _, t, mem = timed(lambda: cu.run(cy, Tg, W=Wg, reverse="auto", trace="cpu", active=act20).abs().sum().backward())
            row.update(yee20_gradient_s=t, yee20_gradient_gib=mem)
            del cy, T3, Tg, W, Wg, epsd
        except Exception as e:
            row.update(yee20_error=str(e)[:200])
        torch.cuda.empty_cache()
    # learned 60 nm: forward and gradient (reverse reconstruction), closure included
    try:
        co = tt.Coarse(dev)
        act = (tt.OUT0 - 3, tt.OUT0 + tt.NOUT + 3)                 # as in design_lens_tio2
        ar = json.load(open(os.path.join(os.path.dirname(ckpt), "args.json")))
        net = tt.ClosureTiO2(ar.get("width", 64), ar.get("depth", 4)).to(dev)
        net.load_state_dict(torch.load(ckpt, map_location=dev))
        for p_ in net.parameters():                                # frozen, as in design_lens_tio2
            p_.requires_grad_(False)
        r = rho[None].to(dev)

        def fwd():                                                 # classical tensors, closure and solver
            with torch.no_grad():
                T_, W_ = co.classical(r)
                Tn_, Wn_ = tt.apply_closure(net, r, T_, W_, co.eps_inf)
                return cu.run(co.cy, Tn_, W=Wn_, active=act).abs().sum()
        fwd()
        _, t, mem = timed(fwd)
        row.update(l60_forward_s=t, l60_forward_gib=mem, cells60=co.grid.n ** 2 * co.grid.nz, steps60=co.grid.steps)
        with torch.no_grad():
            T, Wc = co.classical(r)
            Tn, Wn = tt.apply_closure(net, r, T, Wc, co.eps_inf)
        _, t, _ = timed(lambda: cu.run(co.cy, Tn, W=Wn, active=act).abs().sum())
        row.update(l60_solver_forward_s=t)
        del T, Wc, Tn, Wn

        def grad():                                                # as in design_lens_tio2
            rg = r.clone().requires_grad_(True)
            Sx, Sy, Sz, OD, *W_ = checkpoint(tt.solver_inputs, co, net, rg, use_reentrant=False)
            cu.run_planes(co.cy, Sx, Sy, Sz, None, OD, W=W_, reverse="auto", trace="auto", active=act).abs().sum().backward()
        grad()
        _, t, mem = timed(grad)
        row.update(l60_gradient_s=t, l60_gradient_gib=mem)
        del co, net
    except Exception as e:
        row.update(l60_error=str(e)[:200])
    torch.cuda.empty_cache()
    rows.append(row)
    json.dump(dict(gpu=torch.cuda.get_device_name(0), rows=rows), open(out_json, "w"), indent=1)   # after every row
    print(json.dumps(row), flush=True)
