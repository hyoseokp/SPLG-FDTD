"""Learned closure for dispersive TiO2 volumes on the 60 nm grid, trained through the CUDA solver (octant tensors and
explicit poles, exact adjoint) against the Richardson reference over the spectrum of the data (LH_LAMBDAS_NM).

The classical coarse model (tio2.coarse_classical_vox, computed by the fused kernel of tio2.coarse_classical_fast)
gives octant tensors of eps_inf and per-edge pole weights.
The network reads, at every node of planes 16..40, the 4x4x4 window of 20 nm voxels around the node (permittivity at
the mid-band TiO2 value; silica below, air above) and the 48 classical octant entries, and corrects on planes 17..39 the
Cholesky factors of the 8 octant tensors (scaled to lambda_max <= 1) and the 3 pole weights the node owns
(multiplicatively, capped at the coupling of bulk TiO2 so that every edge stays inside the stable range of the
leapfrog). The output layer is zero-initialized.

usage: LH_LAMBDAS_NM=... python train_tio2.py DATA_DIRS OUT_DIR [--iters N --batch B --width W --depth D --H 1200]"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import tio2

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--iters", type=int, default=4000)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--val", type=int, default=48)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--depth", type=int, default=4)
ap.add_argument("--H", type=int, default=int(os.environ.get("LH_TIO2_H", "1200")))
ap.add_argument("--T-fs", type=float, default=float(os.environ.get("LH_TIO2_T_FS", "60")))
ap.add_argument("--eval-only", default=None)
a = ap.parse_args() if __name__ == "__main__" else ap.parse_args([".", "."])
tio2.install(a.H, a.T_fs)
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import metrics as mt  # noqa: E402
import prep_cuda  # noqa: E402
import train_closure as tc  # noqa: E402
import yee3d_torch as yt  # noqa: E402

DX, KEEP = 60, tc.KEEP
SLAB0 = -tio2.Z_LO_NM // DX                       # node plane of z = 0 (18)
NSLAB = a.H // DX                                  # slab cells (20): nodes SLAB0..SLAB0+NSLAB
NET0, NNET = SLAB0 - 2, NSLAB + 5                  # planes seen: 16..40
OUT0, NOUT = SLAB0 - 1, NSLAB + 3                  # planes corrected: 17..39


def load(dirs):
    sh = sorted(p for d in str(dirs).split(",") for p in Path(d).glob("shard_*.npz"))
    d = [np.load(p) for p in sh]
    rho = torch.tensor(np.concatenate([x["rho"] for x in d]).astype(np.float32))
    o20 = np.concatenate([x["o20"] for x in d])
    o10 = np.concatenate([x["o10"] for x in d])
    seed = np.concatenate([x["seed"] for x in d])
    meta = [json.loads(m) for x in d for m in x["meta"]]
    return rho, torch.tensor((4 * o10 - o20) / 3), torch.tensor(o20), torch.tensor(o10), seed, meta


def _body_layer(conv, h):
    p = F.pad(h, (1, 1, 1, 1, 0, 0), mode="circular")
    p = F.pad(p, (0, 0, 0, 0, 1, 1), mode="replicate")
    return F.gelu(conv(p)) + h


class ClosureTiO2(nn.Module):
    def __init__(self, width=64, depth=4):
        super().__init__()
        self.inp = nn.Conv3d(64 + 48, width, 1)
        self.body = nn.ModuleList([nn.Conv3d(width, width, 3) for _ in range(depth)])
        self.head = nn.Conv3d(width, 48 + 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rho, T):
        B, NY, N = rho.shape[0], T.shape[-2], T.shape[-1]
        # first layer on [4x4x4 voxel window of every node, 48 classical entries]: the window part is a stride-3
        # 4x4x4 convolution of the padded voxel volume (same weights, no window or concatenated tensor formed)
        w = self.inp.weight
        h = F.conv3d(tio2.node_window_volume(rho, NET0, NNET), w[:, :64].reshape(-1, 1, 4, 4, 4), stride=3)
        h = F.gelu(h + F.conv3d(T[:, NET0:NET0 + NNET].permute(0, 2, 3, 1, 4, 5).reshape(B, 48, NNET, NY, N), w[:, 64:],
                                self.inp.bias))
        ckpt = torch.is_grad_enabled() and h.requires_grad and h.numel() > 2 ** 26   # large domains: recompute
        for conv in self.body:
            if ckpt:
                h = checkpoint(_body_layer, conv, h, use_reentrant=False)
            else:
                h = _body_layer(conv, h)
        d = self.head(h)[:, :, OUT0 - NET0:OUT0 - NET0 + NOUT]                        # (B, 51, NOUT, NY, N)
        dT = d[:, :48].reshape(B, 8, 6, NOUT, NY, N).permute(0, 3, 1, 2, 4, 5)       # (B, NOUT, 8, 6, NY, N)
        return dT, d[:, 48:]                                                           # (B, 3, NOUT, NY, N)


def apply_closure(net, rho, T, W, eps_inf_t):
    """Corrected octant tensors and pole weights (whole grid)."""
    dT, dW = net(rho, T)
    Tn = prep_cuda.corrected(T[:, OUT0:OUT0 + NOUT], dT)                            # = train3d.corrected, fused
    Tn = torch.cat([T[:, :OUT0], Tn, T[:, OUT0 + NOUT:]], 1)
    kd = yt.oct_diagonals(Tn)
    Wn = []
    for c, (w, k) in enumerate(zip(W, kd)):
        hi = OUT0 + NOUT if c < 2 else OUT0 + NOUT - 1
        wc = w[:, OUT0:hi] * torch.exp(dW[:, c, :hi - OUT0])
        cap = 1.0 / (eps_inf_t * k[:, OUT0:hi])                                        # coupling of bulk TiO2
        wc = wc / torch.clamp(wc / cap, min=1.0)
        Wn.append(torch.cat([w[:, :OUT0], wc, w[:, hi:]], 1))
    return Tn, Wn


def solver_inputs(co, net, rho):
    """Solver inputs (Sx, Sy, Sz, OD, Wx, Wy, Wz) of the voxels rho: classical tensors, closure (net None: none),
    plane inputs. Wrapped in torch.utils.checkpoint by the design, only rho is kept for the backward pass."""
    T, W = co.classical(rho)
    if net is not None:
        T, W = apply_closure(net, rho, T, W, co.eps_inf)
    Sx, Sy, Sz, _, OD = cu.plane_inputs(T)
    return (Sx, Sy, Sz, OD, *W)


class Coarse:
    def __init__(self, device):
        self.dev = device
        self.grid = yt.Grid(DX, tc.COURANT)
        self.sim = yt.Simulation(self.grid, device)
        fit = json.load(open(Path(__file__).with_name("k0n0_coarse_tio2.json")))["60"]   # air, silica, TiO2 + M
        self.cy = cu.CudaYee(self.sim, fit["k0"], fit["n0"])
        self.eps_inf, coef, self.pole_err = tio2.fit_poles(DX, tc.COURANT)
        self.cy.set_poles(coef, fit["m"])
        self.fit = fit
        self.P = self.grid.nz + 1
        n = self.grid.n
        with torch.no_grad():                                                          # all-silica normalization
            Wz = [torch.zeros(1, self.P, n, n, device=device), torch.zeros(1, self.P, n, n, device=device),
                  torch.zeros(1, self.P - 1, n, n, device=device)]
            self.e_ref = cu.run(self.cy, vol_iso(self.P, n, device), W=Wz)[0, :, 0].mean((-1, -2))

    def classical(self, rho):
        return tio2.coarse_classical_fast(rho, a.H, self.eps_inf, self.P)

    def orders(self, T, W, reverse=None):
        E = cu.run(self.cy, T, W=W, reverse=reverse)
        o = mt.orders_native(E, DX) / self.e_ref[None, :, None, None, None]
        return mt.crop_orders(o, 2 * KEEP + 1)


def vol_iso(P, n, device):
    """Octant tensors of an all-silica domain (normalization run)."""
    T = torch.zeros(1, P, 8, 6, n, n, device=device)
    T[:, :, :, :3] = 1.0 / cm.EPS_SIO2
    return T


def evaluate(co, net, rho, truth, mask, bs, dev):
    rows = {k: [] for k in ("classical_60nm", "learned")}
    with torch.no_grad():
        for i in range(0, len(rho), bs):
            r, t = rho[i:i + bs].to(dev), truth[i:i + bs].to(dev)
            T, W = co.classical(r)
            rows["classical_60nm"].append(mt.rel_error(co.orders(T, list(W)), t, mask).cpu())
            Tn, Wn = apply_closure(net, r, T, W, co.eps_inf)
            rows["learned"].append(mt.rel_error(co.orders(Tn, Wn), t, mask).cpu())
    return {k: torch.cat(v).numpy() for k, v in rows.items()}


if __name__ == "__main__":
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rho, truth, o20, o10, seed, meta = load(a.data)
    is_val = (seed % 10 == 0) if len(rho) >= 10 else np.ones(len(rho), bool)
    va = torch.as_tensor(np.flatnonzero(is_val)[:a.val])
    tr = torch.as_tensor(np.flatnonzero(~is_val)) if len(rho) >= 10 else va
    print(f"train {len(tr)}, val {len(va)}, wavelengths {len(cm.LAMBDAS_NM)}", flush=True)
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // DX, cm.LAMBDAS_NM)), 2 * KEEP + 1).numpy()
    co = Coarse(dev)
    print(f"coarse poles: eps_inf {co.eps_inf:.3f}, max |dn| {co.pole_err:.1e}", flush=True)
    net = ClosureTiO2(a.width, a.depth).to(dev)
    json.dump(dict(vars(a), lambdas=list(cm.LAMBDAS_NM)), open(out / "args.json", "w"), indent=1)
    log = open(out / "train_log.jsonl", "a")
    if a.eval_only:
        net.load_state_dict(torch.load(a.eval_only, map_location=dev))
    else:
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.05)
        t0, best = time.time(), float("inf")
        for it in range(a.iters):
            idx = tr[torch.randint(0, len(tr), (a.batch,))]
            r, t = tc.mirror(rho[idx], truth[idx], bool(torch.rand(()) < 0.5), bool(torch.rand(()) < 0.5))
            r, t = r.to(dev), t.to(dev)
            with torch.no_grad():
                T, W = co.classical(r)
            Tn, Wn = apply_closure(net, r, T, W, co.eps_inf)
            loss = mt.rel_error(co.orders(Tn, Wn), t, mask).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            if it % 25 == 0 or it == a.iters - 1:
                rec = dict(it=it, loss=float(loss.detach()), sec=time.time() - t0)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
            if (it + 1) % 250 == 0 or it == a.iters - 1:
                with torch.no_grad():
                    vl = []
                    for vi in va.split(a.batch):
                        rv = rho[vi].to(dev)
                        T, W = co.classical(rv)
                        Tn, Wn = apply_closure(net, rv, T, W, co.eps_inf)
                        vl.append(mt.rel_error(co.orders(Tn, Wn), truth[vi].to(dev), mask))
                    vloss = float(torch.cat(vl).mean())
                rec = dict(it=it, val=vloss, sec=time.time() - t0)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
                torch.save(net.state_dict(), out / "closure_last.pt")
                if vloss < best:
                    best = vloss
                    torch.save(net.state_dict(), out / "closure.pt")
        net.load_state_dict(torch.load(out / "closure.pt", map_location=dev))
    res = evaluate(co, net, rho[va], truth[va], mask, 2, dev)
    m = torch.as_tensor(mask)
    res["yee20"] = mt.rel_error(o20[va], truth[va], m).numpy()
    res["yee10"] = mt.rel_error(o10[va], truth[va], m).numpy()
    fams = [meta[int(i)]["family"] for i in va]
    summ = {k: dict(mean=float(v.mean()), p90=float(np.quantile(v, 0.9)), mean_per_lambda=v.mean(0).round(4).tolist(),
                    per_family={f: float(v[[x == f for x in fams]].mean()) for f in sorted(set(fams))})
            for k, v in res.items()}
    json.dump(dict(lambdas=list(cm.LAMBDAS_NM), n_val=len(va), summary=summ), open(out / "eval.json", "w"), indent=1)
    np.savez(out / "eval_raw.npz", **res, families=np.array(fams))
    for k, v in summ.items():
        print(f"{k:>16}: mean {v['mean']:.4f}  p90 {v['p90']:.4f}  {v['per_family']}")
