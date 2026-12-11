"""Topology optimization on the 60 nm grid (classical or learned) with exact gradients, and verification at 20 and 10 nm.
  converter   TE0 -> TE1 mode converter between silicon guides (2.4 x 2.4 um footprint, 220 nm silicon in silica, 1500 - 1600 nm)
  deflector   transmission grating on silica that sends both polarizations, at normal incidence and at Bloch phase +-theta, into
              the (+1, 0) order (silicon, 1500 - 1600 nm, 2.4 um period, 600 nm high)
usage: python design.py TASK MODEL OUT [--seed S --iters N]      MODEL: classical or a training folder
       python design.py verify OUT [--grids 20 10]"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import solver as sv
from closure import load_net
import common as cm
import cases as cs
import waveguide as wg


def smooth(x, r):
    """Cone filter of radius r voxels (reflecting edges, or periodic for the deflector)."""
    n = int(r)
    i = torch.arange(-n, n + 1, device=x.device, dtype=x.dtype)
    k = torch.clamp(r - torch.hypot(i[None], i[:, None]), min=0)
    mode = "circular" if x.shape[0] == 120 and x.shape[1] == 120 and smooth.periodic else "replicate"
    return F.conv2d(F.pad(x[None, None], (n,) * 4, mode=mode), (k / k.sum())[None, None])[0, 0]


smooth.periodic = False


def project(x, beta, eta=0.5):
    if beta == math.inf:
        return (x > eta).to(x.dtype)
    t = math.tanh(beta * eta)
    return (t + torch.tanh(beta * (x - eta))) / (t + math.tanh(beta * (1 - eta)))


class Converter:
    shape, R = (120, 120), 5.0                                     # design voxels (z, x), filter radius (100 nm)

    def __init__(self):
        cs.guide_install(H=2400, T_fs=350.0)
        _, w, _ = cs.PLAT["si"]
        self.Z, self.z0 = (cm.Z_HI_NM - cm.Z_LO_NM) // 20, -cm.Z_LO_NM // 20
        self.inp, self.out = cs.strip(cs.N / 2, w), cs.strip(cs.N / 2, 2 * w)
        sec = lambda v: cs.place(v[None], "si")[0]
        self.ports = wg.Port(sec(self.inp), 1), wg.Port(sec(self.out), 3)
        self.sponge = 480

    def volume(self, rho):
        m = torch.zeros(self.Z, cs.N, device=rho.device)
        a = cs.N // 2 - 60
        top = torch.cat([self.inp.to(m)[None].expand(self.z0, -1), torch.zeros(120, cs.N, device=rho.device), self.out.to(m)[None].expand(self.Z - self.z0 - 120, -1)])
        mid = F.pad(rho, (a, cs.N - a - 120, self.z0, self.Z - self.z0 - 120))
        return cs.place(top + mid, "si")

    def figures(self, s, eps, net):
        """(F, modes) powers in the output modes; the objective is the second one (TE1)."""
        src = self.ports[0].source(s)
        if not hasattr(s, "_mode_ref"):
            with torch.no_grad():
                g = cs.place(self.inp[None], "si")[0][None].expand(self.Z, -1, -1).to(s.dev)
                s._mode_ref = self.ports[0].amplitudes(s, wg.solve(s, g, src, net))[0, :, 0]
        a = self.ports[1].amplitudes(s, wg.solve(s, eps, src, net))[0] / s._mode_ref[:, None]
        return a.abs() ** 2

    def objective(self, p):
        return p[:, self.target]

    @property
    def target(self):
        """The antisymmetric TE1 mode of the wide guide: the mode with the largest |Ex| antisymmetric in x."""
        r = self.ports[1].ref
        ex = [np.sum(np.abs(m["e"][0])) / np.sum(np.abs(m["e"])) for m in r]
        anti = [abs(np.sum(m["e"][0])) / np.sum(np.abs(m["e"][0])) < 0.2 for m in r]
        return int(np.argmax([x if a else 0 for x, a in zip(ex, anti)]))


class Deflector:
    shape, R = (120, 120), 5.0
    H, KX = 600, (-0.10, 0.0, 0.10)                                 # Bloch wavevectors kx / k0 at 1550 nm (about +-6 deg in air)

    def __init__(self):
        sv.install(H_nm=self.H, T_fs=200.0, period_nm=2400, lam=np.linspace(1500, 1600, 11))
        smooth.periodic, self.sponge = True, 0
        self.below, self.above = -cm.Z_LO_NM // 20, (cm.Z_HI_NM - self.H) // 20

    def volume(self, rho):
        e = torch.full((self.below, 120, 120), cm.EPS_SIO2, device=rho.device)
        return torch.cat([e, (1 + rho * (3.48 ** 2 - 1))[None].expand(self.H // 20, -1, -1), torch.ones(self.above, 120, 120, device=rho.device)])

    def figures(self, s, eps, net):
        """(F, angles x polarizations) efficiency of the (+1, 0) order: transmitted over incident power."""
        out = []
        lam = torch.tensor(cm.LAMBDAS_NM, device=s.dev, dtype=torch.float64)
        for kx in self.KX:
            k = 2 * math.pi / 1550 * kx
            s.set_bloch(np.array([[k * cm.PERIOD_NM, 0.0]] * 2))
            w = torch.eye(2, device=s.dev).view(2, 2, 1, 1) * s.bloch_phase()
            E = self._pair(s, eps, w, net)
            inc = self._incident(s, w, kx)
            for p in range(2):                                       # p: E along x (p), along y (s)
                o = s.orders(E)[p]
                kt = k + 2 * math.pi / cm.PERIOD_NM
                k0 = 2 * math.pi / lam
                q2, q1 = torch.sqrt(k0 ** 2 - kt ** 2), torch.sqrt((cm.N_SIO2 * k0) ** 2 - k ** 2)
                Yp2, Yp1, Ys2, Ys1 = k0 / q2, cm.N_SIO2 ** 2 * k0 / q1, q2 / k0, q1 / k0
                t = o[:, :, 0, 1].abs() ** 2                          # order (+1, 0), (F, comp)
                i0 = inc[p]
                out.append((Yp2 * t[:, 0] + Ys2 * t[:, 1]) / ((Yp1 if p == 0 else Ys1) * i0))
        return torch.stack(out, 1)

    @staticmethod
    def _pair(s, eps, w, net):
        if s.dx != 60:
            th = s.theta.cpu().numpy()
            out = []
            for i in range(2):
                s.set_bloch(th[i:i + 1])
                out.append(s.run_reference(eps, w[i:i + 1]))
            s.set_bloch(th)
            return torch.cat(out)
        e = eps[None].to(s.dev, s.dtype)
        T = sv.classical(e, s.g.nz + 1)
        T = T if net is None else net(e, T)
        return s.run(T.expand(2, -1, -1, -1, -1, -1), w)

    def _incident(self, s, w, kx):
        """Incident power factor |E|^2 of the same source in silica, per polarization and wavelength (cached)."""
        c = s.__dict__.setdefault("_inc", {})
        if kx not in c:
            with torch.no_grad():
                e = torch.full(((cm.Z_HI_NM - cm.Z_LO_NM) // 20, 120, 120), cm.EPS_SIO2)
                o = s.orders(self._pair(s, e, w, None))
            c[kx] = [o[p, :, p, 0, 0].abs() ** 2 for p in range(2)]
        return c[kx]

    def objective(self, p):
        return p


TASKS = dict(converter=Converter, deflector=Deflector)


def optimize(task, model, out, seed, iters):
    P = TASKS[task]()
    net, st = load_net(model)
    s = sv.Solver(60, sponge_nm=P.sponge, stencils=st)
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor(0.5 + 0.15 * cm._periodic_gauss(torch.randn(1, *P.shape, generator=g), 6.0)[0].numpy() * 20, device="cuda").clamp(0.2, 0.8).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.03, betas=(0.8, 0.95))
    hist, t0 = [], time.time()
    for it in range(iters):
        beta = 4.0 * (64 / 4.0) ** (it / (iters - 1))
        p = P.figures(s, P.volume(project(smooth(x, P.R), beta)), net)
        f = P.objective(p)
        J = -0.1 * torch.log(torch.exp(-f / 0.1).mean())              # soft minimum over wavelengths (and incidences)
        opt.zero_grad()
        (-J).backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0, 1)
        hist.append([float(J), float(f.mean()), float(f.min())])
        if it % 10 == 0 or it == iters - 1:
            print(it, f"beta {beta:.0f} soft-min {hist[-1][0]:.4f} mean {hist[-1][1]:.4f} min {hist[-1][2]:.4f} {time.time() - t0:.0f} s", flush=True)
    with torch.no_grad():
        b = project(smooth(x, P.R), math.inf)
        p = P.figures(s, P.volume(b), net).cpu().numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "design.npz", rho=b.cpu().numpy(), x=x.detach().cpu().numpy(), predicted=p, hist=np.array(hist), lam=np.array(cm.LAMBDAS_NM))
    json.dump(dict(task=task, model=model, seed=seed, iters=iters, seconds=time.time() - t0), open(out / "design.json", "w"))
    print("binary, predicted on the design grid", P.objective(p).mean(), P.objective(p).min(), flush=True)


def verify(out, grids):
    info = json.load(open(out / "design.json"))
    P, d = TASKS[info["task"]](), np.load(out / "design.npz")
    eps = P.volume(torch.tensor(d["rho"])).cuda()
    res = dict(np.load(out / "verify.npz")) if (out / "verify.npz").exists() else {}
    for dx in grids:
        if f"p{dx}" in res:
            continue
        s = sv.Solver(dx, sponge_nm=P.sponge)
        with torch.no_grad():
            res[f"p{dx}"] = P.figures(s, eps, None).cpu().numpy()
        np.savez(out / "verify.npz", **res)
        f = P.objective(res[f"p{dx}"])
        print(out.name, dx, "nm: mean", f.mean().round(4), "min", f.min().round(4), " predicted", P.objective(d["predicted"]).mean().round(4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("model")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--grids", type=int, nargs="+", default=[20, 10])
    a = ap.parse_args()
    if a.task == "verify":
        verify(Path(a.model), a.grids)
    else:
        optimize(a.task, a.model, Path(a.out), a.seed, a.iters)
