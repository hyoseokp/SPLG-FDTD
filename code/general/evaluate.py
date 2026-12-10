"""Evaluation of a trained correction network against the classical 60 nm model and the 20 nm grid; every number is kept per sample and wavelength.
usage: python evaluate.py MODEL_DIR DATA_DIR CASES_DIR OUT.json [held bloch guide rcwa time]"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import solver as sv
import cases as cs
import closure as cl
import common as cm
import rcwa1d
import train as tr
import waveguide as wg


def held(C, net, data):
    out = {}
    for kind in ("train", "gap", "si", "high"):
        rows = []
        for b in tr.load(data, kind, True):
            with torch.no_grad():
                (a, m), (l, _) = C.errors([b]), C.errors([b], net)
            f = sv.rel_error(b["o20"][None].cuda(), b["o"][None].cuda(), [b["meta"]["n_hi"]])[0]
            rows.append(dict(n_hi=b["meta"]["n_hi"], n_lo=b["meta"]["n_lo"], family=b["meta"]["family"], oblique=len(b["meta"]["waves"]) > 1,
                             valid=m[0].tolist(), classical=a[0].tolist(), learned=l[0].tolist(), yee20=f[0].tolist()))
        if rows:
            out[kind] = rows
            mean = lambda k: np.mean([np.array(r[k])[r["valid"]].mean() for r in rows])
            print(kind, len(rows), "classical %.4f learned %.4f 20 nm %.4f" % tuple(map(mean, ("classical", "learned", "yee20"))), flush=True)
    return out


def bloch(s, net, folder):
    rows = []
    for f in sorted(Path(folder).glob("bloch_*.npz")):
        z = np.load(f)
        seed = int(f.stem.split("_")[1])
        _, kind, ang = next(c for c in cs.BLOCH if c[0] == seed)
        eps, th, pol, meta = cs.bloch_case(seed, kind, ang)
        t = (4 * z["o10"] - z["o20"]) / 3
        r = dict(seed=seed, kind=kind, angle=ang, pol=meta["pol"], n_hi=meta["n_hi"])
        with torch.no_grad():
            for k, o in (("classical", cs.bloch_run(s, eps, th, pol).cpu().numpy()), ("learned", cs.bloch_run(s, eps, th, pol, net).cpu().numpy()), ("yee20", z["o20"])):
                e, ok = cs.bloch_error(o, t, th, meta["n_hi"])
                r[k] = e.tolist()
        r["valid"] = ok.tolist()
        rows.append(r)
        print("bloch", seed, kind, ang, meta["pol"], {k: round(float(np.array(r[k])[ok].mean()), 4) for k in ("classical", "learned", "yee20")}, flush=True)
    s.set_bloch(None)
    return rows


def guide(net, st, folder):
    rows = []
    for f in sorted(Path(folder).glob("guide_*.npz")):
        z, name = np.load(f), f.stem[6:]
        cs.guide_install()
        case = cs.guide_case(name)
        ports = wg.Port(case[1], 1), wg.Port(case[2], case[3])
        t = (4 * z["a10"] - z["a20"]) / 3
        r = dict(name=name, ref=[np.abs(t).tolist(), np.angle(t).tolist()])
        for k, n in (("classical", None), ("learned", net), ("yee20", "ref")):
            with torch.no_grad():
                a = z["a20"] if k == "yee20" else cs.guide_amplitudes(sv.Solver(60, sponge_nm=480, stencils=st), name, case, ports, n)
            r[k] = dict(error=(np.sqrt((np.abs(a - t) ** 2).sum(1) / (np.abs(t) ** 2).sum(1))).tolist(), power=(np.abs(a) ** 2).tolist())
        rows.append(r)
        print("guide", name, {k: round(float(np.mean(r[k]["error"])), 4) for k in ("classical", "learned", "yee20")}, flush=True)
    return rows


def rcwa(net, st):
    """Silicon and SiN gratings (period 900 nm, ridge 420 nm, height 480 nm, on silica, air above) at oblique Bloch incidence."""
    rows = []
    lam = np.linspace(1000, 1700, 15)
    sv.install(H_nm=480, T_fs=400.0, period_nm=900, lam=lam)
    solvers = [(dx, n, sv.Solver(dx, stencils=st if dx == 60 else None)) for dx, n in ((60, None), (60, net), (20, None))]
    for n_r in (2.0, 2.4, 3.48):
        for deg in (0, 25):
            kx = 2 * np.pi / 1500 * cm.N_SIO2 * math.sin(math.radians(deg))
            Z, b = (cm.Z_HI_NM - cm.Z_LO_NM) // 20, -cm.Z_LO_NM // 20
            e = torch.full((Z, 45, 45), cm.EPS_SIO2)
            e[b:] = 1.0
            e[b:b + 24, :, 12:33] = n_r ** 2                                                  # ridge 240 - 660 nm
            hom = torch.full_like(e, cm.EPS_SIO2)
            for p in "sp":
                ref = []
                for l in lam:
                    m, t, _ = rcwa1d.orders(l, kx, 900., 420., 480., n_r, 1.0, cm.N_SIO2, 1.0, p)
                    ref.append([t[60 + q] * np.exp(-1j * (2 * np.pi * q / 900) * 450) for q in (-1, 0, 1)])   # ridge centre 450 nm
                ref = np.array(ref)
                prop = np.abs(kx + 2 * np.pi * np.array([-1, 0, 1]) / 900)[None] < 0.97 * 2 * np.pi / lam[:, None]
                r = dict(n=n_r, deg=deg, pol=p)
                for (dx, n, s), k in zip(solvers, ("classical", "learned", "yee20")):
                    s.set_bloch(np.array([[kx * 900, 0.0]]))
                    w = torch.tensor([1., 0.] if p == "p" else [0., 1.], device=s.dev).view(1, 2, 1, 1) * s.bloch_phase()
                    c = 0 if p == "p" else 1
                    with torch.no_grad():
                        o = s.orders(wg.solve(s, e, w, n))[0, :, c, 0].cpu().numpy()
                        i = s.orders(wg.solve(s, hom, w, n))[0, :, c, 0, 0].cpu().numpy()
                    a = np.abs(o[:, [-1, 0, 1]] / i[:, None])
                    ok = (lam >= sv.MIN_PPW * 60 * n_r)[:, None] & prop
                    r[k] = float(np.sqrt((((a - np.abs(ref)) ** 2) * ok).sum() / ((np.abs(ref) ** 2) * ok).sum()))
                rows.append(r)
                print("rcwa", r, flush=True)
    return rows


def timing(net, st):
    """Seconds of one forward run and one gradient of a training-size device."""
    import structures as ss
    sv.install()
    eps, waves, _ = ss.device(3)
    out = {}
    for dx, n in ((60, net), (20, None), (10, None)):
        s = sv.Solver(dx, stencils=st if dx == 60 else None)
        p = s.profile(waves)[None]
        s.e_ref()
        for rep in range(2):
            torch.cuda.synchronize()
            t = time.time()
            with torch.no_grad():
                wg.solve(s, eps, p, n)
            torch.cuda.synchronize()
            out[f"forward_{dx}"] = time.time() - t
        out[f"updates_{dx}"] = s.g.steps * s.n ** 2 * (s.g.nz + 1)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    model, data, folder, dst = sys.argv[1:5]
    what = sys.argv[5:] or ["held", "bloch", "guide", "rcwa", "time"]
    net, st = cl.load_net(model)
    res = json.load(open(dst)) if Path(dst).exists() else {}
    sv.install()
    jobs = dict(held=lambda: held(tr.Coarse(st), net, data), bloch=lambda: bloch(sv.Solver(60, stencils=st), net, folder), guide=lambda: guide(net, st, folder),
                rcwa=lambda: rcwa(net, st), time=lambda: timing(net, st))
    for k in what:
        res[k] = jobs[k]()
        json.dump(res, open(dst, "w"))
