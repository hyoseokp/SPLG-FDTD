"""Learned closure for volumetric structures on the 60 nm grid, trained through the CUDA solver (octant form)
against the Richardson reference over the whole spectrum of the data (LH_LAMBDAS_NM).

The network reads, at every coarse node of the planes 16..31, the 6x6x6 window of the 10 nm permittivity raster
(silica below the slab, air above) and the 48 entries of the classical octant tensors, and corrects the Cholesky
factors of the 8 octant tensors on the planes 17..30 (the 12 slab planes and the two planes that border them);
each tensor is then scaled so that its largest eigenvalue is at most 1. The output layer is zero-initialized.

usage: LH_LAMBDAS_NM=... python train3d.py DATA_DIRS OUT_DIR [--iters N --batch B --width W --depth D]"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as cm
from engine import cu
import metrics as mt
import train_closure as tc
import vol3d
import yee3d_torch as yt

DX, KEEP = tc.DX, tc.KEEP
SLAB0 = 18                      # first coarse node plane inside the slab (z = 30 nm)
NET0, NNET = 16, 16             # planes seen by the network: 16..31
OUT0, NOUT = 17, 14             # planes corrected: 17..30
PADV = 12                       # voxel layers of silica / air added to the raster on each side (120 nm)


def load(dirs):
    sh = sorted(p for d in str(dirs).split(",") for p in Path(d).glob("shard_*.npz"))
    d = [np.load(p) for p in sh]
    rho = torch.tensor(np.concatenate([x["rho"] for x in d]).astype(np.float32))
    o20 = np.concatenate([x["o20"] for x in d])
    o10 = np.concatenate([x["o10"] for x in d])
    seed = np.concatenate([x["seed"] for x in d])
    meta = [json.loads(m) for x in d for m in x["meta"]]
    return rho, torch.tensor((4 * o10 - o20) / 3), torch.tensor(o20), torch.tensor(o10), seed, meta


def node_windows(rho):
    """(B, 216, 16, N, N): the 6x6x6 window of the normalized permittivity around every node of planes 16..31."""
    B, Z, n, _ = rho.shape
    e = (cm.eps_raster(rho) - 1) / (cm.EPS_SIN - 1)
    sub = torch.full((B, PADV, n, n), (cm.EPS_SIO2 - 1) / (cm.EPS_SIN - 1), device=rho.device)
    e = torch.cat([sub, e, torch.zeros(B, PADV, n, n, device=rho.device)], 1)          # z from -120 to 840 nm
    e = torch.roll(e, (3, 3), (-2, -1))
    N = n // 6
    w = e.reshape(B, NNET, 6, N, 6, N, 6).permute(0, 2, 4, 6, 1, 3, 5)                  # (B, 6z, 6y, 6x, 16, N, N)
    return w.reshape(B, 216, NNET, N, N)


def classical(rho, P):
    """Classical octant tensors of the whole grid (B, P, 8, 6, N, N)."""
    return vol3d.full_octant_tensors(vol3d.slab_octant_tensors(rho), P, SLAB0)


class ClosureNet3D(nn.Module):
    def __init__(self, width=64, depth=4):
        super().__init__()
        self.inp = nn.Conv3d(216 + 48, width, 1)
        self.body = nn.ModuleList([nn.Conv3d(width, width, 3) for _ in range(depth)])
        self.head = nn.Conv3d(width, 48, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rho, T):
        B, N = rho.shape[0], T.shape[-1]
        x = torch.cat([node_windows(rho), T[:, NET0:NET0 + NNET].permute(0, 2, 3, 1, 4, 5).reshape(B, 48, NNET, N, N)], 1)
        h = F.gelu(self.inp(x))
        for conv in self.body:
            p = F.pad(h, (1, 1, 1, 1, 0, 0), mode="circular")
            p = F.pad(p, (0, 0, 0, 0, 1, 1), mode="replicate")
            h = F.gelu(conv(p)) + h
        d = self.head(h)[:, :, OUT0 - NET0:OUT0 - NET0 + NOUT]                            # (B, 48, 14, N, N)
        return d.reshape(B, 8, 6, NOUT, N, N).permute(0, 3, 1, 2, 4, 5)                  # (B, 14, 8, 6, N, N)


def _mat(T):
    xx, yy, zz, xy, xz, yz = T.unbind(-1)
    return torch.stack([torch.stack([xx, xy, xz], -1), torch.stack([xy, yy, yz], -1), torch.stack([xz, yz, zz], -1)], -2)


def lam_max3(A):
    """Largest eigenvalue of symmetric 3x3 matrices (closed form, trigonometric); finite gradients also for
    (near-)isotropic matrices, where it returns the mean of the diagonal."""
    q = (A[..., 0, 0] + A[..., 1, 1] + A[..., 2, 2]) / 3
    p1 = A[..., 0, 1] ** 2 + A[..., 0, 2] ** 2 + A[..., 1, 2] ** 2
    p2 = (A[..., 0, 0] - q) ** 2 + (A[..., 1, 1] - q) ** 2 + (A[..., 2, 2] - q) ** 2 + 2 * p1
    iso = p2 < 1e-14
    p = torch.sqrt(torch.where(iso, torch.ones_like(p2), p2) / 6)
    I = torch.eye(3, device=A.device, dtype=A.dtype)
    Bm = (A - q[..., None, None] * I) / p[..., None, None]
    r = (torch.linalg.det(Bm) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    lam = q + 2 * p * torch.cos(torch.acos(r) / 3)
    return torch.where(iso, q, lam)


def corrected(T, d):
    """Octant tensors T (..., 6) [xx, yy, zz, xy, xz, yz] corrected through their Cholesky factors by d (..., 6),
    scaled to lambda_max <= 1; d = 0 returns T."""
    M = _mat(T)
    L = torch.linalg.cholesky(M)
    dg = torch.exp(d[..., :3])
    L00, L11, L22 = L[..., 0, 0] * dg[..., 0], L[..., 1, 1] * dg[..., 1], L[..., 2, 2] * dg[..., 2]
    L10 = L[..., 1, 0] + 0.5 * d[..., 3] * L[..., 0, 0]
    L20 = L[..., 2, 0] + 0.5 * d[..., 4] * L[..., 0, 0]
    L21 = L[..., 2, 1] + 0.5 * d[..., 5] * L[..., 1, 1]
    z = torch.zeros_like(L00)
    Lc = torch.stack([torch.stack([L00, z, z], -1), torch.stack([L10, L11, z], -1), torch.stack([L20, L21, L22], -1)], -2)
    A = Lc @ Lc.transpose(-1, -2)
    s = lam_max3(A).clamp(min=1.0)
    A = A / s[..., None, None]
    return torch.stack([A[..., 0, 0], A[..., 1, 1], A[..., 2, 2], A[..., 0, 1], A[..., 0, 2], A[..., 1, 2]], -1)


def apply_closure(net, rho, Tc):
    """Whole-grid octant tensors with the learned corrections on planes 17..30."""
    d = net(rho, Tc)                                                                   # (B, 14, 8, 6, N, N)
    Ts = Tc[:, OUT0:OUT0 + NOUT].permute(0, 1, 2, 4, 5, 3)                             # (..., 6) last
    Tn = corrected(Ts, d.permute(0, 1, 2, 4, 5, 3)).permute(0, 1, 2, 5, 3, 4)
    return torch.cat([Tc[:, :OUT0], Tn, Tc[:, OUT0 + NOUT:]], 1)


class Coarse3D:
    def __init__(self, device):
        self.dev = device
        self.grid = yt.Grid(DX, tc.COURANT)
        self.sim = yt.Simulation(self.grid, device)
        self.cy = cu.CudaYee(self.sim, tc.FIT["k0"], tc.FIT["n0"])
        self.P = self.grid.nz + 1
        n = self.grid.n
        with torch.no_grad():
            Tp = yt.Hodge(torch.zeros(1, 4, 4, n, n, device=device), eps_layer_uniform=cm.EPS_SIO2,
                          eps_air=cm.EPS_SIO2).plane_tensors(self.grid)
            self.e_ref = cu.run(self.cy, Tp)[0, :, 0].mean((-1, -2))

    def orders(self, T3, reverse=None):
        E = cu.run(self.cy, T3, reverse=reverse)
        o = mt.orders_native(E, DX) / self.e_ref[None, :, None, None, None]
        return mt.crop_orders(o, 2 * KEEP + 1)

    def certify(self, T3):
        lam = self.sim.lambda_max(T3, yt.k_diagonals(T3), None, torch.tensor(tc.FIT["k0"], device=self.dev),
                                  torch.tensor(tc.FIT["n0"], device=self.dev))
        return tc.COURANT ** 2 * lam / 4


def evaluate(co, net, rho, truth, mask, bs, dev):
    rows = {k: [] for k in ("K0N0_octant_subpixel", "learned")}
    with torch.no_grad():
        for i in range(0, len(rho), bs):
            r, t = rho[i:i + bs].to(dev), truth[i:i + bs].to(dev)
            Tc = classical(r, co.P)
            rows["K0N0_octant_subpixel"].append(mt.rel_error(co.orders(Tc), t, mask).cpu())
            rows["learned"].append(mt.rel_error(co.orders(apply_closure(net, r, Tc)), t, mask).cpu())
    return {k: torch.cat(v).numpy() for k, v in rows.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--val", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--eval-only", default=None)
    a = ap.parse_args()
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rho, truth, o20, o10, seed, meta = load(a.data)
    is_val = (seed % 10 == 0) if len(rho) >= 10 else np.ones(len(rho), bool)
    va = torch.as_tensor(np.flatnonzero(is_val)[:a.val])
    tr = torch.as_tensor(np.flatnonzero(~is_val)) if len(rho) >= 10 else va
    print(f"train {len(tr)}, val {len(va)}, wavelengths {len(cm.LAMBDAS_NM)}", flush=True)
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // DX, cm.LAMBDAS_NM)), 2 * KEEP + 1).numpy()
    co = Coarse3D(dev)
    net = ClosureNet3D(a.width, a.depth).to(dev)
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
                Tc = classical(r, co.P)
            loss = mt.rel_error(co.orders(apply_closure(net, r, Tc)), t, mask).mean()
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
                    vl = [mt.rel_error(co.orders(apply_closure(net, rho[vi].to(dev), classical(rho[vi].to(dev), co.P))),
                                       truth[vi].to(dev), mask) for vi in va[:48].split(a.batch)]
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
    res = evaluate(co, net, rho[va], truth[va], mask, 4, dev)
    m = torch.as_tensor(mask)
    res["yee20"] = mt.rel_error(o20[va], truth[va], m).numpy()
    res["yee10"] = mt.rel_error(o10[va], truth[va], m).numpy()
    fams = [meta[int(i)]["family"] for i in va]
    summ = {k: dict(mean=float(v.mean()), p90=float(np.quantile(v, 0.9)), mean_per_lambda=v.mean(0).round(4).tolist(),
                    per_family={f: float(v[[x == f for x in fams]].mean()) for f in sorted(set(fams))})
            for k, v in res.items()}
    with torch.no_grad():
        r = rho[va[:4]].to(dev)
        cert = float(co.certify(apply_closure(net, r, classical(r, co.P))))
    json.dump(dict(lambdas=list(cm.LAMBDAS_NM), n_val=len(va), certificate=cert, summary=summ), open(out / "eval.json", "w"), indent=1)
    np.savez(out / "eval_raw.npz", **res, families=np.array(fams))
    print(f"stability certificate (4 val samples): {cert:.3f}")
    for k, v in summ.items():
        print(f"{k:>22}: mean {v['mean']:.4f}  p90 {v['p90']:.4f}  {v['per_family']}")
