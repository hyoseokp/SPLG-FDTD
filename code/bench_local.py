"""Quick wall-time comparison on the current GPU: TorchFDTD 20 nm forward (no adjoint recording) against the
learned 60 nm solver (forward, and forward + exact adjoint) for a few lateral domain widths.
usage: python bench_local.py CLOSURE.pt 2.4,4.8,7.2"""
import importlib
import os
import sys
import time

import torch

sizes = [float(v) for v in sys.argv[2].split(",")]
rows = []
for L in sizes:
    os.environ["LH_PERIOD_NM"] = str(int(round(L * 1000)))
    import common as cm
    import tfd_ref
    importlib.reload(cm)
    importlib.reload(tfd_ref)
    import cuda_yee as cu
    import hodge_build as hb
    import tfd_fast
    import train_closure as tc
    import yee3d_torch as yt
    tfd_fast.enable()
    n_c = int(round(L * 1000 / tc.DX))
    g = yt.Grid(tc.DX, tc.COURANT, n_lat=n_c)
    cy = cu.CudaYee(yt.Simulation(g, "cuda"), tc.FIT["k0"], tc.FIT["n0"])
    net = tc.load_closure(sys.argv[1]).eval()
    rho = torch.rand(1, n_c * 6, n_c * 6, device="cuda").round()
    with torch.no_grad():
        Ts = hb.full_subpixel(rho, 6)
        T = yt.Hodge(tc.corrected_tensors(Ts, net(rho, Ts))).plane_tensors(g)
    cu.run(cy, T)                                             # warm-up / compile
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        cu.run(cy, T)
    torch.cuda.synchronize()
    t_fwd = time.time() - t0
    Tg = T.detach().requires_grad_(True)
    torch.cuda.synchronize()
    t0 = time.time()
    cu.run(cy, Tg).abs().pow(2).sum().backward()
    torch.cuda.synchronize()
    t_grad = time.time() - t0
    ref = tfd_ref.build(20, nq=2)
    eps = tfd_ref.eps_array(ref["spec"], ref["n"], eps_layer=cm.EPS_SIN)
    tfd_ref.run(ref, eps)
    torch.cuda.synchronize()
    t0 = time.time()
    tfd_ref.run(ref, eps)
    torch.cuda.synchronize()
    t_tfd = time.time() - t0
    row = dict(L_um=L, coarse_cells=n_c * n_c * g.nz, fine_cells=ref["n"] ** 2 * ref["spec"]["nz"], coarse_steps=g.steps,
               fine_steps=ref["steps"], learned_fwd_s=round(t_fwd, 3), learned_grad_s=round(t_grad, 3),
               tfd20_fwd_s=round(t_tfd, 3), speedup_fwd=round(t_tfd / t_fwd, 1))
    rows.append(row)
    print(row, flush=True)
    del ref, cy, T, Tg
    torch.cuda.empty_cache()
