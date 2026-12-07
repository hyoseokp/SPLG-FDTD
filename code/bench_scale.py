"""Cost of the learned 60 nm solver (forward and exact adjoint) and of the TorchFDTD 20 nm reference against
the lateral domain size, on the current GPU. Writes paper/figdata/bench_<gpu>.json."""
import json
import os
import sys
import time

import torch

sizes_um = [float(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "2.4,9.6,24,48").split(",")]
do_tfd = os.environ.get("LH_BENCH_TFD", "1") == "1"

import common as cm   # noqa: E402
import cuda_yee as cu  # noqa: E402
import hodge_build as hb  # noqa: E402
import train_closure as tc  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev = "cuda"
gpu = torch.cuda.get_device_name(0)
rows = []
for L in sizes_um:
    n_c = int(round(L * 1000 / tc.DX))
    g = yt.Grid(tc.DX, tc.COURANT, n_lat=n_c)
    sim = yt.Simulation(g, dev)
    cy = cu.CudaYee(sim, tc.FIT["k0"], tc.FIT["n0"])
    rho = torch.rand(1, n_c * 6, n_c * 6, device=dev)
    net = tc.ClosureNet().to(dev)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    Ts = hb.full_subpixel(rho, 6)
    T = yt.Hodge(tc.corrected_tensors(Ts, net(rho, Ts))).plane_tensors(g).detach().requires_grad_(True)
    torch.cuda.synchronize()
    t_net = time.time() - t0
    t0 = time.time()
    E = cu.run(cy, T)
    torch.cuda.synchronize()
    t_f = time.time() - t0
    t0 = time.time()
    E.abs().pow(2).sum().backward()
    torch.cuda.synchronize()
    t_b = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    cells = n_c * n_c * g.nz
    row = dict(L_um=L, coarse_cells=cells, steps=g.steps, closure_s=t_net, forward_s=t_f, adjoint_s=t_b,
               peak_gib=mem, ns_per_cell_step_fwd=t_f / (cells * g.steps) * 1e9)
    del T, E, Ts, cy, sim
    torch.cuda.empty_cache()
    if do_tfd:
        os.environ["LH_PERIOD_NM"] = str(int(round(L * 1000)))
        import importlib
        import tfd_ref
        importlib.reload(cm)
        importlib.reload(tfd_ref)
        try:
            ref = tfd_ref.build(20, nq=2)
            eps = tfd_ref.eps_array(ref["spec"], ref["n"], eps_layer=cm.EPS_SIN)
            tfd_ref.run(ref, eps)
            torch.cuda.synchronize()
            t0 = time.time()
            tfd_ref.run(ref, eps)
            torch.cuda.synchronize()
            fine = ref["n"] ** 2 * ref["spec"]["nz"]
            row.update(tfd20_forward_s=time.time() - t0, fine_cells=fine, fine_steps=ref["steps"])
        except Exception as e:
            row.update(tfd20_error=str(e)[:200])
        torch.cuda.empty_cache()
    rows.append(row)
    print(row, flush=True)
json.dump(dict(gpu=gpu, rows=rows), open(f"../paper/figdata/bench_{gpu.replace(' ', '_')}.json", "w"), indent=1)
