"""Learned closure for SiN / SiO2 multilayer stacks on the 60 nm grid, trained through the CUDA solver (octant tensors
and explicit poles, exact adjoint) against the Richardson reference over the spectrum of the data (LH_LAMBDAS_NM);
the architecture, inputs and outputs of train_tio2, with the SiN layout of sin.install.

The classical coarse model (sin.coarse_classical_fast) gives octant tensors of eps_inf and per-edge pole weights, with
SiO2 gap fill, SiO2 below the stack and in the cladding, air above the cladding.
The network reads, at every node of planes 16..84, the 4x4x4 window of 20 nm voxels around the node (permittivity at
the mid-band SiN value; silica outside the stack) and the 48 classical octant entries, and corrects on planes 17..83
(the 3840 nm stack, nodes 18..82, and one plane of margin) the Cholesky factors of the 8 octant tensors and the 3 pole
weights the node owns (multiplicatively, capped at the coupling of bulk SiN). The output layer is zero-initialized.

Mirror symmetry (the designs run on a quarter cell with mirror ghosts, d4_yee, which is exact only for a closure that
commutes with the mirrors): every training sample is mirrored in x and / or y at random (exact for the x-polarized
exit orders, train_closure.mirror), and an equivariance penalty (weight --eq) compares the corrected solver inputs of
the batch with those of its image under a random element of D4 (x-, y-mirror, transpose), mapped back (d4_inputs);
the transpose has no exact counterpart in the x-polarized orders, so it enters through the penalty only.

Data-parallel on several GPUs (torchrun --nproc_per_node G): every rank draws the same global batch and takes its
1/G slice, the gradients are averaged over the ranks (explicit all-reduce: the closure is evaluated twice per step, on
the batch and on its D4 image, which the DDP wrapper does not support), the equivariance penalty uses the global sums,
so the step equals the single-GPU step up to float reordering; rank 0 alone logs, validates, saves and evaluates.

usage: LH_LAMBDAS_NM=... python train_sin.py DATA_DIRS OUT_DIR [--iters N --batch B --width W --depth D --eq 0.1]
       LH_LAMBDAS_NM=... torchrun --nproc_per_node 4 train_sin.py DATA_DIRS OUT_DIR --batch 8 ..."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import sin

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--iters", type=int, default=4000)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--val", type=int, default=48)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--depth", type=int, default=4)
ap.add_argument("--eq", type=float, default=0.1, help="weight of the D4 equivariance penalty")
ap.add_argument("--H", type=int, default=int(os.environ.get("LH_SIN_H", "3840")))
ap.add_argument("--clad", type=int, default=int(os.environ.get("LH_SIN_CLAD", "600")))
ap.add_argument("--T-fs", type=float, default=float(os.environ.get("LH_SIN_T_FS", "130")))
ap.add_argument("--truth", default="richardson", choices=("richardson", "o10", "o20"), help="training target")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-eval", action="store_true", help="skip the final evaluation")
ap.add_argument("--eval-only", default=None)
a = ap.parse_args() if __name__ == "__main__" else ap.parse_args([".", "."])
if __name__ == "__main__" and "LOCAL_RANK" in os.environ:                       # torchrun: before any CUDA use
    import cupy
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count())
    cupy.cuda.Device(torch.cuda.current_device()).use()                          # the solver kernels run on it too
sin.install(a.H, a.T_fs, a.clad)
import common as cm  # noqa: E402
from engine import ENGINE, cu, schedule  # noqa: E402
import metrics as mt  # noqa: E402
import prep_cuda  # noqa: E402
import train_closure as tc  # noqa: E402
import yee3d_torch as yt  # noqa: E402

DX, KEEP = 60, tc.KEEP
SLAB0 = -sin.Z_LO_NM // DX                        # node plane of z = 0 (18)
NSLAB = a.H // DX                                  # stack cells (64): nodes SLAB0..SLAB0+NSLAB
NET0, NNET = SLAB0 - 2, NSLAB + 5                  # planes seen: 16..84
OUT0, NOUT = SLAB0 - 1, NSLAB + 3                  # planes corrected: 17..83
TILE = int(os.environ.get("LH_CLOSURE_TILE", "0")) # node rows per strip of the closure network (0: whole domain at once)


def load(dirs, truth="richardson"):
    """Voxels (float16, as stored), training target (Richardson (4 o10 - o20) / 3, or one grid), o20, o10, seeds, meta."""
    sh = sorted(p for d in str(dirs).split(",") for p in Path(d).glob("shard_*.npz"))
    d = [np.load(p) for p in sh]
    rho = torch.tensor(np.concatenate([x["rho"] for x in d]))
    o20 = np.concatenate([x["o20"] for x in d])
    o10 = np.concatenate([x["o10"] for x in d])
    seed = np.concatenate([x["seed"] for x in d])
    meta = [json.loads(m) for x in d for m in x["meta"]]
    t = {"richardson": (4 * o10 - o20) / 3, "o10": o10, "o20": o20}[truth]
    return rho, torch.tensor(t), torch.tensor(o20), torch.tensor(o10), seed, meta


def _body_layer(conv, h):
    p = F.pad(h, (1, 1, 1, 1, 0, 0), mode="circular")
    p = F.pad(p, (0, 0, 0, 0, 1, 1), mode="replicate")
    return F.gelu(conv(p)) + h


class ClosureSiN(nn.Module):
    def __init__(self, width=64, depth=4):
        super().__init__()
        self.inp = nn.Conv3d(64 + 48, width, 1)
        self.body = nn.ModuleList([nn.Conv3d(width, width, 3) for _ in range(depth)])
        self.head = nn.Conv3d(width, 48 + 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rho, T):
        return self.core(rho, T[:, NET0:NET0 + NNET])

    def tiled(self, rho, T, rows, halo=8):
        """forward evaluated in strips of rows node rows (y) with a halo of node rows taken periodically, each strip
        recomputed in the backward pass (checkpoint), so that the activations of one strip at a time are held. The
        halo covers the reach of the network (5 node rows), so the result equals forward."""
        NY, Tn = T.shape[-2], T[:, NET0:NET0 + NNET]
        grad = torch.is_grad_enabled() and (rho.requires_grad or Tn.requires_grad)
        three = torch.arange(3, device=rho.device)
        dT, dW = [], []
        for j0 in range(0, NY, rows):
            j1 = min(j0 + rows, NY)
            idx = torch.arange(j0 - halo, j1 + halo, device=rho.device) % NY
            r, t = rho.index_select(2, (3 * idx[:, None] + three).reshape(-1)), Tn.index_select(-2, idx)
            a_, b_ = checkpoint(self.core, r, t, use_reentrant=False) if grad else self.core(r, t)
            dT.append(a_[..., halo:halo + j1 - j0, :])
            dW.append(b_[..., halo:halo + j1 - j0, :])
        return torch.cat(dT, -2), torch.cat(dW, -2)

    def core(self, rho, Tn):
        """Corrections from the voxels rho and the classical tensors Tn of the planes NET0 .. NET0 + NNET - 1."""
        B, NY, N = rho.shape[0], Tn.shape[-2], Tn.shape[-1]
        # first layer on [4x4x4 voxel window of every node, 48 classical entries]: the window part is a stride-3
        # 4x4x4 convolution of the padded voxel volume (same weights, no window or concatenated tensor formed)
        w = self.inp.weight
        h = F.conv3d(sin.node_window_volume(rho, NET0, NNET), w[:, :64].reshape(-1, 1, 4, 4, 4), stride=3)
        h = F.gelu(h + F.conv3d(Tn.permute(0, 2, 3, 1, 4, 5).reshape(B, 48, NNET, NY, N), w[:, 64:],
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


ClosureTiO2 = ClosureSiN                           # name used by the material-generic design scripts


def apply_closure(net, rho, T, W, eps_inf_t):
    """Corrected octant tensors and pole weights (whole grid)."""
    dT, dW = net.tiled(rho, T, TILE) if TILE else net(rho, T)
    Tn = prep_cuda.corrected(T[:, OUT0:OUT0 + NOUT], dT)
    Tn = torch.cat([T[:, :OUT0], Tn, T[:, OUT0 + NOUT:]], 1)
    kd = yt.oct_diagonals(Tn)
    Wn = []
    for c, (w, k) in enumerate(zip(W, kd)):
        hi = OUT0 + NOUT if c < 2 else OUT0 + NOUT - 1
        wc = w[:, OUT0:hi] * torch.exp(dW[:, c, :hi - OUT0])
        cap = 1.0 / (eps_inf_t * k[:, OUT0:hi])                                        # coupling of bulk SiN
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


# ----------------------------------------------------------------------------- D4 images
# g = (fx, fy, tr): mirror x, mirror y (about the node planes x = 0 and y = 0 of the periodic cell, i.e. voxel
# boundaries), then transpose. Octant o = bx + 2 by + 4 bz; entries [xx, yy, zz, xy, xz, yz].
D4 = [(fx, fy, tr) for tr in (0, 1) for fy in (0, 1) for fx in (0, 1)]
_OCT = {"x": [o ^ 1 for o in range(8)], "y": [o ^ 2 for o in range(8)],
        "t": [(o & 4) | ((o & 1) << 1) | ((o & 2) >> 1) for o in range(8)]}
_SGN = {"x": (1.0, 1.0, 1.0, -1.0, -1.0, 1.0), "y": (1.0, 1.0, 1.0, -1.0, 1.0, -1.0)}


def _ops(g, inverse):
    ops = [o for o, on in zip("xyt", g) if on]
    return ops[::-1] if inverse else ops


def d4_volume(rho, g, inverse=False):
    """Voxels (..., ny, n) of the image of the structure under g (inverse: under g^-1)."""
    for o in _ops(g, inverse):
        rho = rho.flip(-1) if o == "x" else rho.flip(-2) if o == "y" else rho.transpose(-1, -2)
    return rho


def d4_inputs(T, W, g, inverse=False):
    """Octant tensors T (B, P, 8, 6, NY, N) and pole weights [Wx, Wy, Wz] of the image of the structure under g:
    nodes i -> -i (mod N), Ex edges i + 1/2 -> -i - 1/2, octant and sign of the off-diagonal entries by parity."""
    node = lambda t, ax: torch.roll(t.flip(ax), 1, ax)
    Wx, Wy, Wz = W
    for o in _ops(g, inverse):
        if o == "t":
            T = T.transpose(-1, -2)[:, :, _OCT["t"]][:, :, :, [1, 0, 2, 3, 5, 4]]
            Wx, Wy, Wz = Wy.transpose(-1, -2), Wx.transpose(-1, -2), Wz.transpose(-1, -2)
        else:
            ax = -1 if o == "x" else -2
            T = node(T, ax)[:, :, _OCT[o]] * T.new_tensor(_SGN[o])[:, None, None]
            Wx, Wy, Wz = (Wx.flip(-1), node(Wy, -1), node(Wz, -1)) if o == "x" else (node(Wx, -2), Wy.flip(-2), node(Wz, -2))
    return T, [Wx, Wy, Wz]


def equivariance_gap(co, net, r, g, T=None, W=None, Tn=None, Wn=None):
    """||g^-1 C(g r) - C(r)|| / ||C(r) - classical(r)|| over the corrected octant tensors and pole weights (C: closure
    on the classical model; net None: the classical model itself, relative to its own norm)."""
    if T is None:
        T, W = co.classical(r)
    if Tn is None:
        Tn, Wn = (T, W) if net is None else apply_closure(net, r, T, W, co.eps_inf)
    rg = d4_volume(r, g)
    Tg, Wg = co.classical(rg)
    if net is not None:
        Tg, Wg = apply_closure(net, rg, Tg, Wg, co.eps_inf)
    Tb, Wb = d4_inputs(Tg, Wg, g, inverse=True)
    num = (Tb - Tn).pow(2).sum() + sum((x - y).pow(2).sum() for x, y in zip(Wb, Wn))
    if net is None:
        den = T.pow(2).sum() + sum(x.pow(2).sum() for x in W)
    else:
        den = (Tn - T).pow(2).sum() + sum((x - y).pow(2).sum() for x, y in zip(Wn, W)) + 1e-10 * T.pow(2).sum()
    return num, den


class Coarse:
    def __init__(self, device):
        self.dev = device
        fit = json.load(open(Path(__file__).with_name("k0n0_coarse_sin.json")))["60"]   # air, silica, SiN + M
        if ENGINE == "reference":
            self.grid = yt.Grid(DX, fit["dt"])
            self.sim = yt.Simulation(self.grid, device)
        else:
            self.sim = schedule(DX, fit, device, torch.float32, yt.source_waveform)
            self.grid = self.sim.g
        self.cy = cu.CudaYee(self.sim, fit["k0"], fit["n0"])
        if ENGINE == "torchfdtd":
            self.cy.graph = os.environ.get("LH_CUDA_GRAPH", "0") == "1"
        self.eps_inf, coef, self.pole_err = sin.fit_poles(DX, fit["dt"])
        self.cy.set_poles(coef, fit["m"])
        self.fit = fit
        self.P = self.grid.nz + 1
        n = self.grid.n
        with torch.no_grad():                                                          # all-silica normalization
            Wz = [torch.zeros(1, self.P, n, n, device=device), torch.zeros(1, self.P, n, n, device=device),
                  torch.zeros(1, self.P - 1, n, n, device=device)]
            self.e_ref = cu.run(self.cy, vol_iso(self.P, n, device), W=Wz, reverse="auto" if getattr(self.cy, "graph", False) else None)[0, :, 0].mean((-1, -2))

    def classical(self, rho):
        return sin.coarse_classical_fast(rho, self.eps_inf, self.P)

    def orders(self, T, W, reverse=None):
        if getattr(self.cy, "graph", False) and reverse is None:
            raise ValueError("LH_CUDA_GRAPH=1 needs reverse reconstruction. Use 0 for full training gradients.")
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
            r, t = rho[i:i + bs].to(dev).float(), truth[i:i + bs].to(dev)
            T, W = co.classical(r)
            rows["classical_60nm"].append(mt.rel_error(co.orders(T, list(W)), t, mask).cpu())
            Tn, Wn = apply_closure(net, r, T, W, co.eps_inf)
            rows["learned"].append(mt.rel_error(co.orders(Tn, Wn), t, mask).cpu())
    return {k: torch.cat(v).numpy() for k, v in rows.items()}


def equivariance(co, net, rho, mask, dev):
    """Per D4 element: relative gap of the corrected solver inputs (learned, classical), and for the mirrors the
    relative difference of the exit orders of the mirror image, mirrored back, from those of the volume."""
    out = {}
    with torch.no_grad():
        for g in D4[1:]:
            name = "".join(o for o, on in zip(("mx", "my", "t"), g) if on)
            num = {"learned": 0.0, "classical": 0.0}
            den = dict(num)
            orr = {"learned": [], "classical": []}
            for i in range(len(rho)):
                r = rho[i:i + 1].to(dev).float()
                for k, nn_ in (("learned", net), ("classical", None)):
                    a_, b_ = equivariance_gap(co, nn_, r, g)
                    num[k] += float(a_)
                    den[k] += float(b_)
                    if not g[2]:
                        T, W = co.classical(r)
                        Tg, Wg = co.classical(d4_volume(r, g))
                        if nn_ is not None:
                            T, W = apply_closure(nn_, r, T, W, co.eps_inf)
                            Tg, Wg = apply_closure(nn_, d4_volume(r, g), Tg, Wg, co.eps_inf)
                        o, og = co.orders(T, list(W)), co.orders(Tg, list(Wg))
                        orr[k].append(float(mt.rel_error(tc.mirror(r, og, g[0], g[1])[1], o, mask).mean()))
            out[name] = {f"inputs_{k}": (num[k] / max(den[k], 1e-30)) ** 0.5 for k in num}
            if not g[2]:
                out[name].update({f"orders_{k}": float(np.mean(v)) for k, v in orr.items()})
    return out


def step_loss(co, net, r, t, g, mask, eq, world, nd_sum):
    """(loss, rel. order error, equivariance gap) of one rank's slice r, t of the global batch: the gradient of loss,
    averaged over the ranks, is that of the global objective mean rel. error + eq sqrt(N / D + 1e-8), where N, D are the
    equivariance-gap sums over the global batch (D held fixed) and nd_sum sums a tensor over the ranks."""
    with torch.no_grad():
        T, W = co.classical(r)
    Tn, Wn = apply_closure(net, r, T, W, co.eps_inf)
    loss_o = mt.rel_error(co.orders(Tn, Wn), t, mask).mean()                       # mean over the slice
    if eq <= 0:
        return loss_o, loss_o, torch.zeros((), device=r.device)
    num, den = equivariance_gap(co, net, r, g, T, W, Tn, Wn)
    nd = nd_sum(torch.stack([num.detach(), den.detach()]))                          # global sums
    loss_e = (nd[0] / nd[1] + 1e-8).sqrt()
    return loss_o + eq * world * num / (2 * loss_e * nd[1]), loss_o, loss_e


def _allreduce(x, world):
    """Sum of x over the ranks, in place (gloo: through host memory)."""
    import torch.distributed as dist
    if world > 1:
        if dist.get_backend() == "gloo" and x.is_cuda:
            y = x.cpu()
            dist.all_reduce(y)
            x.copy_(y)
        else:
            dist.all_reduce(x)
    return x


if __name__ == "__main__":
    import torch.distributed as dist
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    dev = f"cuda:{torch.cuda.current_device()}"
    if world > 1:
        dist.init_process_group(os.environ.get("LH_DIST_BACKEND", "nccl"), timeout=datetime.timedelta(hours=3))
        assert a.batch % world == 0, "the global batch must split evenly over the ranks"
    main = rank == 0
    say = print if main else (lambda *x, **k: None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rho, truth, o20, o10, seed, meta = load(a.data, a.truth)
    is_val = (seed % 10 == 0) if len(rho) >= 10 else np.ones(len(rho), bool)
    va = torch.as_tensor(np.flatnonzero(is_val)[:a.val])
    tr = torch.as_tensor(np.flatnonzero(~is_val)) if len(rho) >= 10 else va
    say(f"train {len(tr)}, val {len(va)}, wavelengths {len(cm.LAMBDAS_NM)}, ranks {world}, target {a.truth}", flush=True)
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // DX, cm.LAMBDAS_NM)), 2 * KEEP + 1).numpy()
    co = Coarse(dev)
    say(f"coarse dt {co.fit['dt']}, poles: eps_inf {co.eps_inf:.3f}, max |dn| {co.pole_err:.1e}", flush=True)
    torch.manual_seed(a.seed)                                                       # same model and batches on all ranks
    net = ClosureSiN(a.width, a.depth).to(dev)
    params = list(net.parameters())
    if main:
        json.dump(dict(vars(a), lambdas=list(cm.LAMBDAS_NM), world=world), open(out / "args.json", "w"), indent=1)
        log = open(out / "train_log.jsonl", "a")
    if a.eval_only:
        net.load_state_dict(torch.load(a.eval_only, map_location=dev))
    else:
        opt = torch.optim.Adam(params, lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.05)
        t0, best = time.time(), float("inf")
        bl = a.batch // world
        for it in range(a.iters):
            idx = tr[torch.randint(0, len(tr), (a.batch,))]                          # global batch (same on all ranks)
            fl = torch.rand(len(idx), 2) < 0.5                                          # per-sample mirrors
            g = D4[int(torch.randint(1, 8, ()))]                                        # D4 element of the penalty
            sl = slice(rank * bl, (rank + 1) * bl)                                      # this rank's slice
            pairs = [tc.mirror(rho[i:i + 1], truth[i:i + 1], bool(fx), bool(fy)) for i, (fx, fy) in zip(idx[sl].tolist(), fl[sl])]
            r, t = torch.cat([p[0] for p in pairs]).to(dev).float(), torch.cat([p[1] for p in pairs]).to(dev)
            loss, loss_o, loss_e = step_loss(co, net, r, t, g, mask, a.eq, world, lambda x: _allreduce(x, world))
            opt.zero_grad()
            loss.backward()
            if world > 1:
                flat = _allreduce(torch.cat([p_.grad.reshape(-1) for p_ in params]), world) / world
                for p_, gr in zip(params, flat.split([p_.numel() for p_ in params])):
                    p_.grad.copy_(gr.view_as(p_))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if it % 25 == 0 or it == a.iters - 1:
                lo = float(_allreduce(loss_o.detach().clone(), world)) / world
                if main:
                    rec = dict(it=it, loss=lo, eq=float(loss_e), sec=time.time() - t0)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(rec, flush=True)
            if main and ((it + 1) % 250 == 0 or it == a.iters - 1):
                with torch.no_grad():
                    vl = []
                    for vi in va.split(a.batch):
                        rv = rho[vi].to(dev).float()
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
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if not main or a.no_eval:
        raise SystemExit(0)
    if not a.eval_only:
        net.load_state_dict(torch.load(out / "closure.pt", map_location=dev))
    res = evaluate(co, net, rho[va], truth[va], mask, 2, dev)
    m = torch.as_tensor(mask)
    res["yee20"] = mt.rel_error(o20[va], truth[va], m).numpy()
    res["yee10"] = mt.rel_error(o10[va], truth[va], m).numpy()
    groups = {"family": [meta[int(i)]["family"] for i in va], "stack": [meta[int(i)].get("stack", "?") for i in va],
              "sym": [meta[int(i)].get("sym", "?") for i in va]}
    summ = {k: dict(mean=float(v.mean()), p90=float(np.quantile(v, 0.9)), mean_per_lambda=v.mean(0).round(4).tolist(),
                    **{f"per_{gk}": {f: float(v[[x == f for x in gv]].mean()) for f in sorted(set(gv))}
                       for gk, gv in groups.items()})
            for k, v in res.items()}
    eqv = equivariance(co, net, rho[va[:8]], mask, dev)
    json.dump(dict(lambdas=list(cm.LAMBDAS_NM), n_val=len(va), summary=summ, equivariance=eqv), open(out / "eval.json", "w"),
              indent=1)
    np.savez(out / "eval_raw.npz", **res, families=np.array(groups["family"]))
    for k, v in summ.items():
        print(f"{k:>16}: mean {v['mean']:.4f}  p90 {v['p90']:.4f}  {v['per_stack']}")
    for k, v in eqv.items():
        print(f"equivariance {k:>6}: " + "  ".join(f"{kk} {vv:.2e}" for kk, vv in v.items()))
