"""Trains the correction network through the 60 nm solver against the Richardson limit of the exit orders.
usage: python train.py DATA_DIR OUT_DIR [--iters N --batch B --lr LR --stencils FILE --hours H]
Training shards: train_*.npz with seeds below 900000. Evaluation every --every iterations on the shards of seeds from 900000 (train:
new structures, same index range; gap: unseen indices 2.2 - 2.5; si: n = 3.48). Resumes from OUT_DIR/last.pt."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import solver as sv  # first: sets the module path
import closure as cl
import structures as ss

HOLD = 900000


def load(data, kind, held, limit=None):
    """Load a split, retaining exact seed IDs for held-out comparisons."""
    out = []
    for f in sorted(Path(data).glob(f"{kind}_*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        for i, seed in enumerate(z["seed"]):
            if (seed >= HOLD) != held or (limit and len(out) >= limit):
                continue
            eps, waves, meta = ss.device(int(seed), kind)
            if json.dumps(meta) != str(z["meta"][i]):
                raise ValueError(f"structure of seed {seed} changed")
            ss.layers(eps).copy_(torch.tensor(z["dev"][i]))
            o10, o20 = z["o10"][i], z["o20"][i]
            out.append(dict(seed=int(seed), eps=eps, waves=waves, meta=meta,
                            o=torch.tensor((4 * o10 - o20) / 3), o20=torch.tensor(o20)))
    return out


class Coarse:
    def __init__(self, stencils):
        self.s = sv.Solver(60, stencils=stencils)
        self.P = self.s.g.nz + 1

    def errors(self, batch, net=None, frame=cl.ID, tensors=sv.classical):
        """Relative error (B, F) against the Richardson limit, and its validity mask."""
        eps = torch.stack([b["eps"] for b in batch]).cuda().float()
        T = tensors(eps, self.P)
        T = T if net is None else net(eps, T, frame)
        o = self.s.orders(self.s.run(T, torch.stack([self.s.profile(b["waves"]) for b in batch])))
        return sv.rel_error(o, torch.stack([b["o"] for b in batch]).cuda(), [b["meta"]["n_hi"] for b in batch])


def evaluate(C, sets, net=None, **kw):
    out = {}
    with torch.no_grad():
        for k, v in sets.items():
            e = [C.errors([b], net, **kw) for b in v]
            out[k] = float(np.mean([float(r[m].mean()) for r, m in e]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--hours", type=float, default=100)
    ap.add_argument("--stencils", default=str(Path(__file__).with_name("k0n0_60_0.42.json")))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="number of training samples")
    ap.add_argument("--no-vanish", action="store_true", help="ablation: correction not tied to zero in homogeneous media")
    ap.add_argument("--no-frames", action="store_true", help="ablation: fixed frame")
    ap.add_argument("--octants", action="store_true", help="ablation: start from the octant model without the edge average")
    a = ap.parse_args()
    out, t0 = Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "last.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else None
    if state is not None and not {"opt", "sched"} <= state.keys():
        ap.error(f"{checkpoint} has no optimizer or scheduler state. Use a new training directory.")
    sv.install()
    C = Coarse(json.load(open(a.stencils)))
    train = load(a.data, "train", False, a.limit)
    base_model = sv.octants if a.octants else sv.classical
    torch.manual_seed(a.seed)
    sets = {k: load(a.data, k, True) for k in ("train", "gap", "si")}
    sets = {k: v for k, v in sets.items() if v}
    net = cl.Closure(vanish=not a.no_vanish).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=0.05 * a.lr)
    it, hist = 0, []
    if state is not None:
        net.load_state_dict(state["net"]), opt.load_state_dict(state["opt"]), sched.load_state_dict(state["sched"])
        it, hist = state["it"], state["hist"]
    base = evaluate(C, sets, tensors=base_model)
    print(f"{len(train)} training samples, start at {it}; classical " + " ".join(f"{k} {v:.4f}" for k, v in base.items()), flush=True)
    run = []
    while it < a.iters:
        rng = np.random.default_rng([a.seed, it])
        batch = [train[i] for i in rng.choice(len(train), a.batch, replace=len(train) < a.batch)]
        e, m = C.errors(batch, net, cl.ID if a.no_frames else cl.FRAMES[rng.integers(48)], base_model)
        loss = ((e * m).sum(1) / m.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        assert torch.isfinite(g), it
        opt.step(), sched.step()
        it += 1
        run.append(loss.item())
        if it % a.every == 0 or it == a.iters or time.time() - t0 > 3600 * a.hours:
            v = evaluate(C, sets, net, tensors=base_model)
            hist.append(dict(it=it, loss=float(np.mean(run)), **v))
            print(f"{it} loss {np.mean(run):.4f} " + " ".join(f"{k} {v[k]:.4f} ({v[k] / base[k]:.2f}x)" for k in v) + f" {time.time() - t0:.0f} s", flush=True)
            run = []
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it, hist=hist, base=base, args=vars(a),
                            stencils=json.load(open(a.stencils))), out / "last.tmp")
            (out / "last.tmp").replace(out / "last.pt")
            json.dump(dict(base=base, hist=hist), open(out / "history.json", "w"), indent=1)
            if time.time() - t0 > 3600 * a.hours:
                break
