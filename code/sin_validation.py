"""Validation of the SiN chain, output paper/figdata/sin_validation.json.
(1) Double precision, random drive, SiN stencils and poles with M (k0n0_coarse_sin.json, fit_poles): fused CUDA forward
    and adjoint against automatic differentiation of the independent torch implementation; reverse reconstruction against
    the checkpointed adjoint.
(2) Single precision, the production problem with the trained closure on held-out volumes: stability certificate
    dt^2 lambda_max / 4 of the classical and of the learned operators, gradient by reverse reconstruction against the
    checkpointed gradient and the drift of the rebuilt state, peak memory.
(3) Long runs (--long): exit orders of the learned scheme over 130, 400 and 1000 fs stay finite and bounded.
usage: python sin_validation.py CLOSURE.pt DATA_DIR [--long]"""
import json
import os
import subprocess
import sys
from pathlib import Path

CL, DATA = sys.argv[1], sys.argv[2]
LAM = ",".join(str(v) for v in json.load(open(Path(CL).with_name("args.json")))["lambdas"])
os.environ.setdefault("LH_LAMBDAS_NM", LAM)
T_FS = float(os.environ.get("LH_SIN_T_FS", "130"))
os.environ["LH_SIN_T_FS"] = str(T_FS)
os.environ.setdefault("LH_PERIOD_NM", "2400")

import numpy as np  # noqa: E402
import torch        # noqa: E402

import train_sin as ts  # noqa: E402
import common as cm     # noqa: E402
from engine import cu   # noqa: E402
import sin              # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev, dt64 = "cuda", torch.float64
OUT = Path(__file__).parent.parent / "paper" / "figdata" / "sin_validation.json"
rel = lambda a, b: float((a - b).norm() / b.norm())


def heldout(n, seed_step=10):
    rho, seeds, fam = [], [], []
    for p in sorted(Path(DATA).glob("shard_*.npz")):
        d = np.load(p)
        for i, s in enumerate(d["seed"]):
            if s % seed_step == 0:
                rho.append(torch.tensor(d["rho"][i].astype(np.float32)))
                seeds.append(int(s))
                fam.append(json.loads(str(d["meta"][i]))["family"])
        if len(rho) >= n:
            break
    return torch.stack(rho[:n]).to(dev), seeds[:n], fam[:n]


def part_exact():
    from test_cuda_octant import random_octants
    from test_cuda_ade import weights
    FIT = json.load(open(Path(__file__).with_name("k0n0_coarse_sin.json")))["60"]
    _, COEF, _ = sin.fit_poles(60, FIT["dt"])
    gen = torch.Generator().manual_seed(3)
    sin.install(480, 30.0, 120)
    g = yt.Grid(60, FIT["dt"], n_lat=6)
    g.steps = 70
    sim = yt.Simulation(g, dev, dtype=dt64, chunk=16)
    sim.wave = torch.randn(g.steps, generator=gen, dtype=dt64).to(dev)
    k0, n0, m = [torch.tensor(FIT[k], device=dev, dtype=dt64) for k in ("k0", "n0", "m")]
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"], chunk=16)
    cy.wave = sim.wave.cpu().numpy()
    cy.set_poles(COEF, FIT["m"])
    P, ks = g.nz + 1, g.spec["k_slab"]
    T3 = random_octants(2, P, g.n, gen)
    W = weights(P, g.n, gen, ks[0], ks[1])
    Wd = (torch.randn(2, len(cm.LAMBDAS_NM), 2, g.n, g.n, generator=gen, dtype=dt64)
          + 1j * torch.randn(2, len(cm.LAMBDAS_NM), 2, g.n, g.n, generator=gen, dtype=dt64)).to(dev)

    class _H(yt.Hodge):
        def __init__(self, T):
            super().__init__(T[:, 0, :4, :4], k0=k0, n0=n0)
            self.T = T

        def plane_tensors(self, grid):
            return self.T

    def both(fn):
        Tg = T3.detach().clone().requires_grad_(True)
        Wg = [w.detach().clone().requires_grad_(True) for w in W]
        E = fn(Tg, Wg)
        return (E.detach(), *torch.autograd.grad((Wd * E).real.sum(), [Tg, *Wg]))

    Et, *gt = both(lambda T, Wg: sim.run(_H(T), check_cfl=False, ade=dict(coef=COEF, W=Wg, m=m)))
    Ec, *gc = both(lambda T, Wg: cu.run(cy, T, W=Wg))
    res = dict(forward=float((Ec - Et).abs().max() / Et.abs().max()), grad_tensors=rel(gc[0], gt[0]),
               grad_pole_weights=[rel(a, b) for a, b in zip(gc[1:], gt[1:])])
    g.steps = 90
    sim = yt.Simulation(g, dev, dtype=dt64)
    sim.wave = torch.randn(g.steps, generator=gen, dtype=dt64).to(dev)
    cy = cu.CudaYee(sim, FIT["k0"], FIT["n0"])
    cy.wave = sim.wave.cpu().numpy()
    cy.set_poles(COEF, FIT["m"])
    a, b = cu.interior_interval(cy)
    E0, *d0 = both(lambda T, Wg: cu.run(cy, T, W=Wg))
    E1, *d1 = both(lambda T, Wg: cu.run(cy, T, W=Wg, reverse=(a, b)))
    sl = slice(a + 1, b + 1)
    res.update(reverse_forward=float((E1 - E0).abs().max() / E0.abs().max()), reverse_grad_tensors=rel(d1[0][:, sl], d0[0][:, sl]),
               reverse_grad_pole_weights=[rel(x[:, sl], y[:, sl]) for x, y in zip(d1[1:], d0[1:])], reverse_drift=float(cy.last_drift))
    return res


def part_production():
    co = ts.Coarse(dev)
    # The historical power iteration is an independent numerical diagnostic.
    probe = yt.Simulation(yt.Grid(60, co.fit["dt"]), dev)
    ar = json.load(open(Path(CL).with_name("args.json")))
    net = ts.ClosureSiN(ar["width"], ar["depth"]).to(dev).eval()
    net.load_state_dict(torch.load(CL, map_location=dev))
    k0, n0 = torch.tensor(co.fit["k0"], device=dev), torch.tensor(co.fit["n0"], device=dev)
    rho, seeds, fam = heldout(int(os.environ.get("LH_VAL_N", "8")))
    certs = dict(classical=[], learned=[])
    with torch.no_grad():
        for i in range(len(rho)):
            r = rho[i:i + 1].float()
            T, W = co.classical(r)
            certs["classical"].append(float(probe.lambda_max(T, yt.k_diagonals(T), None, k0, n0)) * co.fit["dt"] ** 2 / 4)
            Tn, Wn = ts.apply_closure(net, r, T, W, co.eps_inf)
            certs["learned"].append(float(probe.lambda_max(Tn, yt.k_diagonals(Tn), None, k0, n0)) * co.fit["dt"] ** 2 / 4)
    print("certificates", {k: (round(min(v), 3), round(max(v), 3)) for k, v in certs.items()}, flush=True)
    r = rho[:2].float()
    with torch.no_grad():
        T, W = co.classical(r)
        Tn, Wn = ts.apply_closure(net, r, T, W, co.eps_inf)
    gen = torch.Generator(device=dev).manual_seed(5)
    F = len(cm.LAMBDAS_NM)
    G = torch.randn(2, F, 2, co.grid.n, co.grid.n, generator=gen, device=dev) + 1j * torch.randn(2, F, 2, co.grid.n, co.grid.n, generator=gen, device=dev)

    def grads(reverse):
        Tg = Tn.detach().clone().requires_grad_(True)
        Wg = [w.detach().clone().requires_grad_(True) for w in Wn]
        torch.cuda.reset_peak_memory_stats()
        E = cu.run(co.cy, Tg, W=Wg, reverse=reverse)
        (G * E).real.sum().backward()
        return E.detach(), Tg.grad, [w.grad for w in Wg], torch.cuda.max_memory_allocated() / 2 ** 30

    a, b = cu.interior_interval(co.cy)
    sl = slice(a + 1, b + 1)
    E0, g0, w0, m0 = grads(None)
    E1, g1, w1, m1 = grads("auto")
    res = dict(steps=co.grid.steps, certificates=certs, seeds=seeds, families=fam, pole_err_60nm=float(co.pole_err), eps_inf_60nm=float(co.eps_inf),
               production_forward=float((E1 - E0).abs().max() / E0.abs().max()), production_grad_tensors=rel(g1[:, sl], g0[:, sl]),
               production_grad_pole_weights=[rel(x[:, sl], y[:, sl]) for x, y in zip(w1, w0)], production_drift=float(co.cy.last_drift),
               peak_checkpointed_gib=m0, peak_reverse_gib=m1)
    print(res["production_forward"], res["production_grad_tensors"], res["production_grad_pole_weights"], res["production_drift"], flush=True)
    return res


def part_long():
    co = ts.Coarse(dev)
    ar = json.load(open(Path(CL).with_name("args.json")))
    net = ts.ClosureSiN(ar["width"], ar["depth"]).to(dev).eval()
    net.load_state_dict(torch.load(CL, map_location=dev))
    rho, *_ = heldout(4)
    rho = torch.cat([rho.float(), torch.ones_like(rho[:1]).float()])
    with torch.no_grad():
        T, W = co.classical(rho)
        Tn, Wn = ts.apply_closure(net, rho, T, W, co.eps_inf)
        o = co.orders(Tn, Wn)
    return dict(T_fs=T_FS, finite=bool(torch.isfinite(o).all()), norm=o.abs().pow(2).sum((-1, -2, -3)).sqrt().max(1).values.cpu().numpy().round(4).tolist())


if __name__ == "__main__":
    if "--long-one" in sys.argv:
        print("LONG " + json.dumps(part_long()), flush=True)
        raise SystemExit
    out = json.load(open(OUT)) if OUT.exists() else {}
    if "--long" in sys.argv:
        out["long"] = []
        for T in (130, 400, 1000):
            r = subprocess.run([sys.executable, __file__, CL, DATA, "--long-one"], capture_output=True, text=True, env=dict(os.environ, LH_SIN_T_FS=str(T)))
            line = [x for x in r.stdout.split("\n") if x.startswith("LONG ")]
            print(T, line[0] if line else r.stderr[-400:], flush=True)
            if line:
                out["long"].append(json.loads(line[0][5:]))
    else:
        out["production"] = part_production()
        out["exact"] = part_exact()
        print(out["exact"], flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
