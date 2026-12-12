"""Learned subcell closure on the 60 nm grid, trained through the solver against the Richardson reference.

Operator: K = S K0 S + offdiag(K_loc), N = N0, with K0, N0 the analytic dispersion fit (frozen) and K_loc the
edge-triplet tensors of the layer: classical full-tensor subpixel corrected by a CNN of the 10 nm pattern.
Every correction keeps each quadrant tensor SPD with lambda_max <= 1 (Cholesky factor, eigenvalue cap),
so K stays symmetric positive definite; Maxwell enters as the solver itself, not as a loss term.

usage: python train_closure.py DATA_DIR OUT_DIR [--iters N] [--batch B] [--val V] [--eval-only CKPT]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as cm
from engine import cu
import hodge_build as hb
import metrics as mt
import yee3d_torch as yt

DX, COURANT, KEEP = 60, 0.42, 12
FIT = json.load(open(Path(__file__).with_name("k0n0_fit.json")))[str(COURANT)]


def load(data_dir):
    sh = sorted(p for d in str(data_dir).split(",") for p in Path(d).glob("shard_*.npz"))
    d = [np.load(p) for p in sh]
    rho = torch.tensor(np.concatenate([x["rho"] for x in d]).astype(np.float32))
    o20 = np.concatenate([x["o20"] for x in d])
    o10 = np.concatenate([x["o10"] for x in d])
    seed = np.concatenate([x["seed"] for x in d])
    truth = torch.tensor((4 * o10 - o20) / 3)
    return rho, truth, torch.tensor(o20), torch.tensor(o10), seed


def mirror(rho, o, fx, fy):
    """Mirror x and/or y of a pattern (10 nm raster) and of its x-polarized exit orders (m, n index order
    of fft: index -m is (n - m) % n). Under x -> -x: o_x(m, n) -> o_x(-m, n), o_y -> -o_y(-m, n)."""
    if fx:
        rho = rho.flip(-1)                       # pixel p -> -p-1 (pixel centres mirror about x = 0)
        o = torch.roll(o.flip(-1), 1, -1)
        o = torch.stack([o[..., 0, :, :], -o[..., 1, :, :]], -3)
    if fy:
        rho = rho.flip(-2)
        o = torch.roll(o.flip(-2), 1, -2)
        o = torch.stack([o[..., 0, :, :], -o[..., 1, :, :]], -3)
    return rho, o


class ClosureNet(nn.Module):
    """Pattern (10 nm) -> per-node, per-quadrant corrections for the bottom, interior and top layer planes."""

    def __init__(self, m=6, width=64, depth=4, nsets=3):
        super().__init__()
        self.m, self.nsets = m, nsets
        cin = m * m + 16
        layers = [nn.Conv2d(cin, width, 3, padding=1, padding_mode="circular"), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Conv2d(width, width, 3, padding=1, padding_mode="circular"), nn.GELU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, nsets * 4 * 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rho, T_sub):
        B, n = rho.shape[0], rho.shape[-1] // self.m
        h = self.m // 2
        win = torch.roll(rho, (h, h), (-2, -1)).reshape(B, n, self.m, n, self.m).permute(0, 2, 4, 1, 3)
        x = torch.cat([win.reshape(B, self.m * self.m, n, n), T_sub.reshape(B, 16, n, n)], 1)
        return self.head(self.body(x)).reshape(B, self.nsets, 4, 4, n, n)       # (set, quad, param)


def load_closure(path, device="cuda"):
    """ClosureNet with the width/depth recorded in args.json next to the checkpoint (defaults 64/4)."""
    args = Path(path).with_name("args.json")
    a = json.load(open(args)) if args.exists() else {}
    net = ClosureNet(width=a.get("width", 64), depth=a.get("depth", 4), nsets=a.get("nsets", 3)).to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    return net


def base_sets(T_sub, nsets):
    """(B, nsets, 4, 4, N, N) base tensors: the layer tensors for the layer sets, isotropic substrate / air
    inverse permittivity for the two adjacent planes when nsets == 5."""
    lay = T_sub[:, None].expand(-1, 3, -1, -1, -1, -1)
    if nsets == 3:
        return lay
    iso = lambda e: torch.tensor([1 / e, 0.0, 1 / e, 1 / e], device=T_sub.device, dtype=T_sub.dtype).view(1, 1, 1, 4, 1, 1).expand(
        T_sub.shape[0], 1, 4, 4, *T_sub.shape[-2:])
    return torch.cat([iso(cm.EPS_SIO2), lay, iso(1.0)], 1)


def corrected_tensors(T_sub, d):
    """T_sub (B,4,4,N,N) [xx, xy, yy, zz]; d (B,S,4,4,N,N) with S = 3 (layer planes) or 5 (plus the adjacent
    substrate and air planes) -> (B,S,4,4,N,N) SPD, lambda_max <= 1."""
    Tb = base_sets(T_sub, d.shape[1])
    xx, xy, yy, zz = [Tb[:, :, :, i] for i in range(4)]
    l11 = xx.clamp_min(1e-6).sqrt()
    l21 = xy / l11
    l22 = (yy - l21 ** 2).clamp_min(1e-6).sqrt()
    l11 = l11 * torch.exp(d[:, :, :, 0])
    l21 = l21 + 0.5 * d[:, :, :, 1] * l11
    l22 = l22 * torch.exp(d[:, :, :, 2])
    zz = zz * torch.exp(d[:, :, :, 3])
    a, b, c = l11 ** 2, l11 * l21, l21 ** 2 + l22 ** 2
    lam = 0.5 * (a + c) + torch.sqrt(0.25 * (a - c) ** 2 + b ** 2 + 1e-12)   # eps: finite gradient where a = c, b = 0
    s = torch.clamp(lam, min=1.0)                                     # cap lambda_max at 1 (eps >= 1)
    return torch.stack([a / s, b / s, c / s, zz.clamp(max=1.0)], 3)


class Coarse:
    """60 nm solver: fused CUDA kernels with the exact adjoint (cuda_yee), K0/N0 frozen."""

    def __init__(self, device):
        self.dev = device
        self.grid = yt.Grid(DX, COURANT)
        self.sim = yt.Simulation(self.grid, device)
        self.cy = cu.CudaYee(self.sim, FIT["k0"], FIT["n0"])
        self.cy_k0, self.cy_n0 = torch.tensor(FIT["k0"], device=device), torch.tensor(FIT["n0"], device=device)
        self.cy_yee = cu.CudaYee(self.sim, None, None)
        n = self.grid.n
        with torch.no_grad():
            T = torch.zeros(1, 4, 4, n, n, device=device)
            Tp = yt.Hodge(T, eps_layer_uniform=cm.EPS_SIO2, eps_air=cm.EPS_SIO2).plane_tensors(self.grid)
            self.e_ref = cu.run(self.cy, Tp)[0, :, 0].mean((-1, -2))
            self.e_ref_yee = cu.run(self.cy_yee, Tp)[0, :, 0].mean((-1, -2))

    def orders(self, T_layer, dispersion=True):
        Tp = yt.Hodge(T_layer).plane_tensors(self.grid)
        E = cu.run(self.cy if dispersion else self.cy_yee, Tp)
        ref = self.e_ref if dispersion else self.e_ref_yee
        o = mt.orders_native(E, DX) / ref[None, :, None, None, None]
        return mt.crop_orders(o, 2 * KEEP + 1)

    def certify(self, T_layer):
        """Power-iteration stability certificate: dt^2 lambda_max(N0 C K C^T) / 4 (< 1 required)."""
        T = yt.Hodge(T_layer).plane_tensors(self.grid)
        kd = yt.k_diagonals(T)
        lam = self.sim.lambda_max(T, kd, None, self.cy_k0, self.cy_n0)
        return COURANT ** 2 * lam / 4


def loss_fn(pred, truth, mask):
    return mt.rel_error(pred, truth, mask).mean()


def evaluate(coarse, net, rho, truth, mask, bs, dev):
    rows = {k: [] for k in ("staircase", "diag_subpixel", "full_subpixel", "K0N0_full_subpixel", "learned")}
    with torch.no_grad():
        for i in range(0, len(rho), bs):
            r, t = rho[i:i + bs].to(dev), truth[i:i + bs].to(dev)
            Ts = hb.full_subpixel(r, 6)
            for name, T, disp in (("staircase", hb.staircase(r, 6), False), ("diag_subpixel", hb.diagonal_subpixel(r, 6), False),
                                  ("full_subpixel", Ts, False), ("K0N0_full_subpixel", Ts, True)):
                rows[name].append(mt.rel_error(coarse.orders(T, disp), t, mask).cpu())
            if net is not None:
                rows["learned"].append(mt.rel_error(coarse.orders(corrected_tensors(Ts, net(r, Ts)), True), t, mask).cpu())
    return {k: torch.cat(v).numpy() for k, v in rows.items() if v}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-only", default=None)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--nsets", type=int, default=3)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rho, truth, o20, o10, seed = load(a.data)
    is_val = (seed % 10 == 0) if len(rho) >= 10 else np.ones(len(rho), bool)
    va = torch.as_tensor(np.flatnonzero(is_val)[:a.val])
    tr = torch.as_tensor(np.flatnonzero(~is_val)) if len(rho) >= 10 else va
    nval = len(va)
    print(f"train {len(tr)}, val {nval}", flush=True)
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // DX, cm.LAMBDAS_NM)), 2 * KEEP + 1).numpy()
    coarse = Coarse(dev)
    net = ClosureNet(width=a.width, depth=a.depth, nsets=a.nsets).to(dev)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    log = open(out / "train_log.jsonl", "a")
    if a.eval_only:
        net.load_state_dict(torch.load(a.eval_only, map_location=dev))
    else:
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.05)
        ntr = len(tr)
        t0 = time.time()
        best = float("inf")
        for it in range(a.iters):
            idx = tr[torch.randint(0, ntr, (a.batch,))]
            r, t = rho[idx], truth[idx]
            fx, fy = bool(torch.rand(()) < 0.5), bool(torch.rand(()) < 0.5)
            r, t = mirror(r, t, fx, fy)
            r, t = r.to(dev), t.to(dev)
            Ts = hb.full_subpixel(r, 6)
            pred = coarse.orders(corrected_tensors(Ts, net(r, Ts)))
            loss = loss_fn(pred, t, mask)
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
                    for i in range(0, min(len(va), 48), a.batch):
                        vi = va[i:i + a.batch]
                        rv = rho[vi].to(dev)
                        Tv = hb.full_subpixel(rv, 6)
                        vl.append(mt.rel_error(coarse.orders(corrected_tensors(Tv, net(rv, Tv))), truth[vi].to(dev), mask))
                    vloss = float(torch.cat(vl).mean())
                rec = dict(it=it, val=vloss, sec=time.time() - t0)
                log.write(json.dumps(rec) + chr(10))
                log.flush()
                print(rec, flush=True)
                torch.save(net.state_dict(), out / "closure_last.pt")
                if vloss < best:
                    best = vloss
                    torch.save(net.state_dict(), out / "closure.pt")
        net.load_state_dict(torch.load(out / "closure.pt", map_location=dev))
    res = evaluate(coarse, net, rho[va], truth[va], mask, a.batch, dev)
    res["certificate"] = np.array([coarse.certify(corrected_tensors(T, net(r, T)))
                                   for r in rho[va][:4].to(dev)[:, None] for T in [hb.full_subpixel(r, 6)]])
    # reference grids against the continuum reference, same metric
    m = torch.as_tensor(mask)
    res["yee20"] = mt.rel_error(o20[va], truth[va], m).numpy()
    res["yee10"] = mt.rel_error(o10[va], truth[va], m).numpy()
    cert = res.pop("certificate")
    summ = {k: dict(mean_per_lambda=v.mean(0).round(4).tolist(), mean=float(v.mean()), p90=float(np.quantile(v, 0.9)))
            for k, v in res.items()}
    json.dump(dict(lambdas=cm.LAMBDAS_NM, n_val=nval, summary=summ, stability_certificate_max=float(cert.max())),
              open(out / "eval.json", "w"), indent=1)
    print(f"stability certificate dt^2 lambda_max/4 (max over 4 val samples): {float(cert.max()):.3f}", flush=True)
    np.savez(out / "eval_raw.npz", **res)
    for k, v in summ.items():
        print(f"{k:>20}: mean {v['mean']:.4f}  p90 {v['p90']:.4f}  per lambda {v['mean_per_lambda']}", flush=True)
