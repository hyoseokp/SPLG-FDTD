"""Physics-enhanced deep surrogate (PEDS, Pestourie et al., Nat. Mach. Intell. 5, 1458 (2023)) on the data of train.py.

As in the original, a network generates one permittivity per coarse cell, which is mixed with the downsampled geometry,
G = w generator(eps) + (1 - w) downsample(eps), with w learned (started at 0.05 in the original, --w0 here), and G is the input of a coarse Maxwell solver
through which the network is trained. Adapted to this problem:
  generator  convolutional (the original reads 10 hole widths, here voxels), width, depth and reach of closure.Closure; its output
             multiplies the mean permittivity of the cell by a factor between 1/4.5 and 4.5 (unbounded factors diverge in training)
             and starts at 1, so that training starts from the coarse solver
  solver     60 nm FDTD, every edge takes the mean of its four cells. --solver corrected: stencils of the learned grid;
             --solver yee: standard Yee operators
Samples, loss, optimizer, schedule, batches and random frames are those of train.py; the weights of the last iteration are used.

usage: python peds.py DATA_DIR OUT_DIR [--solver corrected|yee --iters N --seed S --limit N] | python peds.py DATA_DIR OUT_DIR --check"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import solver as sv  # first: sets the module path
import closure as cl
import common as cm
import structures as ss
import train as tr
import yee3d_torch as yt

D = 4                                                          # layers = reach beyond the device in cells


def turn_back(v, fr):
    """Inverse of closure.turn_vox."""
    p, s = fr
    return cl.turn_vox(cl.turn_vox(v, (tuple(p.index(a) for a in range(3)), (0, 0, 0))), (cl.ID[0], s))


class PEDS(nn.Module):
    def __init__(self, w0=0.05, width=64):
        super().__init__()
        self.inp = nn.Conv3d(1, width, 5, stride=3)            # 100 nm window around every cell
        self.body = nn.ModuleList(nn.Conv3d(width, width, 3) for _ in range(D))
        self.head = nn.Conv3d(width, 1, 1)
        self.w = nn.Parameter(torch.tensor(float(w0)))
        nn.init.zeros_(self.head.weight), nn.init.zeros_(self.head.bias)

    def forward(self, eps, frame=cl.ID):
        """Permittivity of the 60 nm cells (B, Z, N, N) from 20 nm voxels; generated on the device and D cells around it."""
        down = F.avg_pool3d(eps[:, None], 3)[:, 0]
        k0, k1 = cm.grid_spec(60)["k_slab"]
        k0, k1, p = k0 - D, k1 + D, 3 * D + 1
        v = F.pad(torch.log(eps[:, None, 3 * k0 - p:3 * k1 + p]), (p, p, p, p, 0, 0), mode="circular")[:, 0]
        h = F.gelu(self.inp(cl.turn_vox(v, frame)[:, None]))
        for c in self.body:
            h = F.gelu(c(h)) + h[..., 1:-1, 1:-1, 1:-1]
        gen = down[:, k0:k1] * torch.exp(1.5 * torch.tanh(turn_back(self.head(h)[:, 0], frame)))
        w = self.w.clamp(0, 1)
        return torch.cat([down[:, :k0], w * gen + (1 - w) * down[:, k0:k1], down[:, k1:]], 1)


def downsample(eps, frame=None):
    return F.avg_pool3d(eps[:, None], 3)[:, 0]


def inverse_edges(cells):
    """Inverse permittivity at Ex, Ey, Ez: mean of the four cells around every edge, not below vacuum."""
    z = torch.cat([cells[:, :1], cells, cells[:, -1:]], 1)
    z = 0.5 * (z[:, 1:] + z[:, :-1])                           # node planes
    up = lambda v, ax: 0.5 * (v + v.roll(1, ax))
    return [1 / e.clamp_min(1.0) for e in (up(z, 2), up(z, 3), up(up(cells, 2), 3))]


class Coarse(tr.Coarse):
    def errors(self, batch, net=downsample, frame=cl.ID, **_):
        eps = torch.stack([b["eps"] for b in batch]).cuda().float()
        S = [k.sqrt() for k in inverse_edges(net(eps, frame))]
        o = self.s.orders(self.s._solve(*S, None, torch.stack([self.s.profile(b["waves"]) for b in batch])))
        return sv.rel_error(o, torch.stack([b["o"] for b in batch]).cuda(), [b["meta"]["n_hi"] for b in batch])


def evaluate(C, sets, net=downsample):
    """Mean errors, and per sample and wavelength."""
    rows = {}
    with torch.no_grad():
        for k, v in sets.items():
            e = [C.errors([b], net) for b in v]
            rows[k] = [dict(n_hi=b["meta"]["n_hi"], family=b["meta"]["family"], valid=m[0].tolist(), error=r[0].tolist()) for b, (r, m) in zip(v, e)]
    return {k: float(np.mean([np.array(r["error"])[r["valid"]].mean() for r in v])) for k, v in rows.items()}, rows


def check(C, train):
    """Cell-aligned columns: edges along the columns are exact in both models. Inverse of the frames. Gradient against finite differences."""
    n = cm.PERIOD_NM // 20
    eps = torch.full((1, (cm.Z_HI_NM - cm.Z_LO_NM) // 20, n, n), 2.0, device="cuda")
    eps[:, :, 15:45, 30:54] = 9.0
    a, b = inverse_edges(downsample(eps))[2], yt.oct_diagonals(sv.classical(eps, C.P))[2]
    print("columns, max difference of 1 / eps at Ez from the classical model:", float((a - b).abs().max()))
    net, e = PEDS().cuda(), train[0]["eps"][None].cuda().float()
    print("parameters", sum(p.numel() for p in net.parameters()), "closure", sum(p.numel() for p in cl.Closure().parameters()))
    v = torch.rand(1, 6, 6, 6)
    assert all(torch.equal(turn_back(cl.turn_vox(v, f), f), v) for f in cl.FRAMES)
    cells = downsample(e).requires_grad_()
    prof = C.s.profile(train[0]["waves"])[None]
    t = train[0]["o"][None].cuda()

    def L(c):
        r, m = sv.rel_error(C.s.orders(C.s._solve(*[k.sqrt() for k in inverse_edges(c)], None, prof)), t, [train[0]["meta"]["n_hi"]])
        return r[m].mean()
    G, = torch.autograd.grad(L(cells), cells)
    torch.manual_seed(1)
    d = F.avg_pool3d(torch.randn_like(cells)[:, None], 3, 1, 1)[:, 0] * (cells.detach() > 1.2)
    for h in (2e-2, 5e-3):
        with torch.no_grad():
            print(f"directional derivative: adjoint {float((G * d).sum()):.5f}, finite difference (h {h}) {float(L(cells + h * d) - L(cells - h * d)) / (2 * h):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--solver", choices=("corrected", "yee"), default="corrected")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w0", type=float, default=0.05)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out, t0 = Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    sv.install()
    st = json.load(open(Path(__file__).with_name("k0n0_60_0.42.json")))
    C = Coarse(st if a.solver == "corrected" else dict(dt=st["dt"], k0=None, n0=None))
    train = tr.load(a.data, "train", False, 4 if a.check else a.limit)
    if a.check:
        check(C, train)
        raise SystemExit
    sets = {k: tr.load(a.data, k, True) for k in ("train", "gap", "si")}
    torch.manual_seed(a.seed)
    net = PEDS(a.w0).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=0.05 * a.lr)
    base, base_rows = evaluate(C, sets)
    print(f"{a.solver}, {len(train)} training samples, coarse solver alone " + " ".join(f"{k} {v:.4f}" for k, v in base.items()), flush=True)
    hist, run = [], []
    for it in range(1, a.iters + 1):
        rng = np.random.default_rng([a.seed, it - 1])
        batch = [train[i] for i in rng.choice(len(train), a.batch, replace=len(train) < a.batch)]
        e, m = C.errors(batch, net, cl.FRAMES[rng.integers(48)])
        loss = ((e * m).sum(1) / m.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        assert torch.isfinite(g), it
        opt.step(), sched.step()
        run.append(loss.item())
        if it % a.every == 0 or it == a.iters:
            v, rows = evaluate(C, sets, net)
            hist.append(dict(it=it, loss=float(np.mean(run)), w=net.w.item(), **v))
            print(f"{it} loss {np.mean(run):.4f} w {net.w.item():.3f} " + " ".join(f"{k} {x:.4f}" for k, x in v.items()) + f" {time.time() - t0:.0f} s", flush=True)
            run = []
            torch.save(dict(net=net.state_dict(), args=vars(a)), out / "last.pt")
            json.dump(dict(args=vars(a), n_train=len(train), base=base, base_rows=base_rows, hist=hist, rows=rows), open(out / "history.json", "w"))
