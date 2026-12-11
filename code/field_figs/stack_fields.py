"""Time-domain E fields of one held-out SiN stack (data_sin, seed % 10 == 0) on the grids of Fig. 3: learned and
classical 60 nm (the paper closure, runs_pod/closure_sin/closure.pt), dispersion-optimized 20 nm and 10 nm (the data
generator's solvers, k0n0_fine_sin.json). Same layout, pulse, poles and inputs as gen_data_sin.py / train_sin.py;
the time loop is the one of cuda_yee._Run (forward only) with snapshots added.

Per grid it stores:
  snaps   full 3D Ex at the requested physical times (fs), E after step n taken at t = (n + 1) dt; coarse grids at
          their own steps, fine grids by 4-point Lagrange interpolation in time onto the same instants
  probe   x-z slice of Ex (y node through the cell centre) every --probe-fs (choice of the instants)
  trace   laterally uniform Ex at z = -360 nm of an all-silica run on an 8 x 8 cell (source amplitude scale per grid)
  orders  exit orders of the full 130 fs run, normalized like the data set (validation against the shard / eval)
usage: python stack_fields.py --seed 360 --grids 60,20,10 --times 20,30,40 [--probe-fs 1] [--out DIR]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE, ROOT = HERE.parent, HERE.parents[1]
sys.path.insert(0, str(CODE))
os.environ.setdefault("LH_LAMBDAS_NM", (ROOT / "rp" / "lambdas50.txt").read_text().strip())

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=360)
ap.add_argument("--grids", default="60,20,10")
ap.add_argument("--times", default="", help="snapshot instants (fs)")
ap.add_argument("--probe-fs", type=float, default=1.0)
ap.add_argument("--frames-fs", type=float, default=0.0, help="movie frames: x-z slices at t = k * this (fs), time-interpolated")
ap.add_argument("--frames-until", type=float, default=60.0)
ap.add_argument("--tag", default="")
ap.add_argument("--dft-lams", default="", help="wavelengths (nm, from LH_LAMBDAS_NM) of the x-z slice DFT and the lateral-mean DFT per plane")
ap.add_argument("--closure", default=str(ROOT / "runs_pod" / "closure_sin" / "closure.pt"))
ap.add_argument("--data", default=str(ROOT / "data_sin"))
ap.add_argument("--out", default=str(ROOT / "runs" / "field_figs"))
ap.add_argument("--no-full", action="store_true", help="stop after the last snapshot (no exit-order validation)")
a = ap.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_sin as ts  # noqa: E402  (installs the 3840 nm stack layout)
import sin  # noqa: E402
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import metrics as mt  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev = "cuda"
TIMES = [float(v) for v in a.times.split(",") if v]
DSEL = [int(np.argmin(np.abs(np.array(cm.LAMBDAS_NM) - float(v)))) for v in a.dft_lams.split(",") if v]
Z_TRACE_NM = -360


def load_stack(seed):
    s0 = seed - seed % 5
    for p in sorted(Path(a.data).glob("shard_*.npz")):
        d = np.load(p)
        if seed in d["seed"]:
            i = int(np.flatnonzero(d["seed"] == seed)[0])
            return torch.tensor(d["rho"][i].astype(np.float32)), json.loads(d["meta"][i]), d["o20"][i], d["o10"][i]
    raise SystemExit(f"seed {seed} not found (shard near {s0})")


def fine_solver(dx, n_lat=None):
    fit = json.load(open(CODE / "k0n0_fine_sin.json"))[str(dx)]
    g = yt.Grid(dx, fit["dt"], n_lat=n_lat)
    cy = cu.CudaYee(yt.Simulation(g, dev), fit["k0"], fit["n0"])
    ei, coef, _ = sin.fit_poles(dx, fit["dt"])
    cy.set_poles(coef, fit["m"])
    return g, cy, ei


def coarse_small():
    fit = json.load(open(CODE / "k0n0_coarse_sin.json"))["60"]
    g = yt.Grid(60, fit["dt"], n_lat=8)
    cy = cu.CudaYee(yt.Simulation(g, dev), fit["k0"], fit["n0"])
    _, coef, _ = sin.fit_poles(60, fit["dt"])
    cy.set_poles(coef, fit["m"])
    return g, cy


def lagrange4(u):
    """Weights of the samples at offsets -1, 0, 1, 2 for the point u in [0, 1)."""
    x = np.array([-1.0, 0.0, 1.0, 2.0])
    return [float(np.prod([(u - x[m]) / (x[k] - x[m]) for m in range(4) if m != k])) for k in range(4)]


def run(cy, g, S, OD, W, active, times, probe_every, j_probe, k_trace, nsteps, frames=(), dsel=()):
    """Forward loop of cuda_yee._Run with snapshots. Returns acc (exit DFT), snaps {t: (B, P, NY, N) cpu},
    probe (steps, B, P, N) cpu, trace (steps,) at plane k_trace (lateral mean)."""
    cy.active = None if active is None else (max(int(active[0]), 0), min(int(active[1]), g.nz))
    B = S[0].shape[0]
    st, buf = cy.new_state(B), cy.buffers(B)
    F = cy.dft.shape[1]
    acc = torch.zeros((B, F, 2, 2, cy.ny, cy.nx), device=dev, dtype=cy.dtype)
    dt_fs = g.dt_s * 1e15
    plan, fplan = {}, {}                                                # step -> [(time or frame, weight)]
    for fi, t in enumerate(frames):
        s = t / dt_fs - 1
        n0 = int(np.floor(s + 1e-9))
        u = s - n0
        ws = [0.0, 1.0, 0.0, 0.0] if abs(u) < 1e-6 else lagrange4(u)
        for k, w in enumerate(ws):
            if w != 0.0 and n0 - 1 + k >= 0:
                fplan.setdefault(n0 - 1 + k, []).append((fi, w))
    fbuf = torch.zeros((len(frames), B, g.nz + 1, cy.nx), device=dev, dtype=cy.dtype) if len(frames) else None
    if len(dsel):
        dsel_t = torch.tensor(list(dsel), device=dev)
        xzd = torch.zeros((2, len(dsel), B, g.nz + 1, cy.nx), device=dev, dtype=cy.dtype)
        zld = torch.zeros((2, len(dsel), B, g.nz + 1), device=dev, dtype=cy.dtype)
    for t in times:
        s = t / dt_fs - 1
        n0 = int(np.floor(s + 1e-9))
        u = s - n0
        ws = [0.0, 1.0, 0.0, 0.0] if abs(u) < 1e-6 else lagrange4(u)
        for k, w in enumerate(ws):
            if w != 0.0:
                plan.setdefault(n0 - 1 + k, []).append((t, w))
    snaps = {t: torch.zeros_like(st["Ex"]) for t in times}
    probe, trace = [], []
    for n in range(nsteps):
        cy.step(st, n, S, None, "x", acc, buf, OD=OD, W=W)
        for t, w in plan.get(n, ()):
            snaps[t].add_(st["Ex"], alpha=w)
        if len(dsel):
            w = cy.dft[n].index_select(0, dsel_t)                       # (nsel, 2)
            e, em = st["Ex"][:, :, j_probe], st["Ex"].mean((-1, -2))
            for c in (0, 1):
                xzd[c].add_(w[:, c, None, None, None] * e[None])
                zld[c].add_(w[:, c, None, None] * em[None])
        for fi, w in fplan.get(n, ()):
            fbuf[fi].add_(st["Ex"][:, :, j_probe], alpha=w)
        if probe_every and n % probe_every == probe_every - 1:
            probe.append(st["Ex"][:, :, j_probe].cpu())
        if k_trace is not None:
            trace.append(st["Ex"][:, k_trace].mean((-1, -2)))
    torch.cuda.synchronize()
    if fbuf is not None:
        run.frames = fbuf.cpu()
    if len(dsel):
        run.xzd = torch.complex(xzd[0], xzd[1]).cpu()
        run.zld = torch.complex(zld[0], zld[1]).cpu()
    return (acc, {t: v.cpu() for t, v in snaps.items()}, torch.stack(probe, 0) if probe else None,
            torch.stack(trace, 0).cpu() if trace else None)


def k_of(g, z_nm):
    k = (z_nm - cm.Z_LO_NM) / g.dx_nm
    assert abs(k - round(k)) < 1e-9
    return int(round(k))


def silica_trace(cy, g, nsteps):
    """Lateral-mean Ex at z = -360 nm of an all-silica run on the small cell (W = 0), and its exit DFT mean."""
    P, n = g.nz + 1, g.n
    s = (1 / cm.EPS_SIO2) ** 0.5
    S = [torch.full((1, p, n, n), s, device=dev) for p in (P, P, P - 1)]
    W = [torch.zeros((1, p, n, n), device=dev) for p in (P, P, P - 1)]
    OD = torch.zeros((1, P, 12, n, n), device=dev) if g.dx_nm == 60 else None
    acc, _, _, tr = run(cy, g, S, OD, W, None, [], 0, 0, k_of(g, Z_TRACE_NM), nsteps)
    e = torch.complex(acc[:, :, 0], acc[:, :, 1])[0, :, 0].mean((-1, -2))
    return tr[:, 0].numpy(), e


def main():
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rho, meta, o20, o10 = load_stack(a.seed)
    rg, _ = sin.random_sin(a.seed)
    print(f"seed {a.seed}: {meta['family']}, regenerated voxels max |diff| {float((rg - rho).abs().max()):.2e}", flush=True)
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // ts.DX, cm.LAMBDAS_NM)), 2 * ts.KEEP + 1)
    truth = torch.tensor((4 * o10 - o20) / 3)[None]
    for dx in [int(v) for v in a.grids.split(",")]:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        rec = dict(dx=dx, times=np.array(TIMES), seed=a.seed, family=meta["family"])
        if dx == 60:
            co = ts.Coarse(dev)
            g, cy = co.grid, co.cy
            net = ts.ClosureSiN(64, 4).to(dev).eval()
            net.load_state_dict(torch.load(a.closure, map_location=dev))
            r = rho[None].to(dev)
            with torch.no_grad():
                T, Wc = co.classical(r)
                Tn, Wn = ts.apply_closure(net, r, T, Wc, co.eps_inf)
                T2 = torch.cat([Tn, T], 0)                              # batch: learned, classical
                W2 = [torch.cat([x, y], 0).contiguous() for x, y in zip(Wn, Wc)]
                Sx, Sy, Sz, _, OD = cu.plane_inputs(T2)
            S, OD, W, active = [x.contiguous() for x in (Sx, Sy, Sz)], OD.contiguous(), W2, None
            del net, T, Tn, T2, Wc, Wn
            names = ["learned60", "classical60"]
            small_g, small_cy = coarse_small()
        else:
            g, cy, ei = fine_solver(dx)
            with torch.no_grad():
                eps, Wf = sin.reference_edges(rho.to(dev), dx, ei)
                S = [(1 / e)[None].sqrt().contiguous() for e in eps]
                W = [w[None].contiguous() for w in Wf]
            del eps, Wf
            OD = None
            k0, k1 = g.spec["k_slab"]
            active = (k0 - 3, k1 + 3)
            names = [f"yee{dx}"]
            small_g, small_cy, _ = fine_solver(dx, n_lat=8)
        torch.cuda.empty_cache()
        dt_fs = g.dt_s * 1e15
        FR = np.arange(1, int(round(a.frames_until / a.frames_fs)) + 1) * a.frames_fs if a.frames_fs > 0 else np.array([])
        need = int(np.ceil(max(list(TIMES) + list(FR), default=0) / dt_fs)) + 3
        nsteps = min(need, g.steps) if a.no_full else g.steps
        probe_every = max(1, int(round(a.probe_fs / dt_fs))) if a.probe_fs > 0 else 0
        j_probe = g.n // 2                                              # y = period / 2 (a node of every grid)
        t1 = time.time()
        with torch.no_grad():
            acc, snaps, probe, _ = run(cy, g, S, OD, W, active, TIMES, probe_every, j_probe, None, nsteps, list(FR), DSEL)
        t_run = time.time() - t1
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        E = torch.complex(acc[:, :, 0], acc[:, :, 1])
        del acc, S, W, OD
        torch.cuda.empty_cache()
        with torch.no_grad():
            tr, e_ref_small = silica_trace(small_cy, small_g, small_g.steps)
        e_ref = co.e_ref if dx == 60 else e_ref_small
        rec.update(dt_fs=dt_fs, steps_run=nsteps, steps_full=g.steps, probe_every=probe_every,
                   probe_dt_fs=probe_every * dt_fs, z_nodes=g.spec["z_nodes"], k_slab=np.array(g.spec["k_slab"]),
                   k_air=g.spec["k_air"], k_mon=g.spec["k_mon"], k_src=g.spec["k_src"], pml=g.spec["pml"], j_probe=j_probe,
                   trace=tr, trace_dt_fs=small_g.dt_s * 1e15)
        val = {}
        if nsteps == g.steps:
            o = mt.crop_orders(mt.orders_native(E, dx) / e_ref[None, :, None, None, None], 2 * ts.KEEP + 1).cpu()
            if dx == 60:
                val["e_ref_small_vs_full"] = float((e_ref_small.cpu() - co.e_ref.cpu()).abs().max() / co.e_ref.abs().max())
            for b, nm in enumerate(names):
                val[f"{nm}_err_vs_richardson_mean"] = float(mt.rel_error(o[b:b + 1], truth, mask).mean())
            if dx in (20, 10):
                ref = torch.tensor({20: o20, 10: o10}[dx])[None]
                val[f"yee{dx}_vs_shard_maxrel"] = float(((o - ref).abs().max() / ref.abs().max()))
            rec["orders"] = o.numpy()
        for b, nm in enumerate(names):
            for t in TIMES:
                rec[f"snap_{nm}_{t:g}"] = snaps[t][b].numpy()
            if probe is not None:
                rec[f"probe_{nm}"] = probe[:, b].numpy()
        rec["names"] = np.array(names)
        if DSEL:
            assert nsteps == g.steps, "the DFT needs the full run"
            er = e_ref.cpu()[DSEL]
            rec["dft_lam_nm"] = np.array([cm.LAMBDAS_NM[i] for i in DSEL])
            for b, nm in enumerate(names):
                rec[f"dftxz_{nm}"] = (run.xzd[:, b] / er[:, None, None]).numpy().astype(np.complex64)
                rec[f"dftz_{nm}"] = (run.zld[:, b] / er[:, None]).numpy().astype(np.complex64)
        if len(FR):
            rec["frame_times_fs"] = FR
            for b, nm in enumerate(names):
                rec[f"frames_{nm}"] = run.frames[:, b].numpy()
        info = dict(dx=dx, names=names, seconds_total=time.time() - t0, seconds_main_run=t_run, steps=nsteps,
                    peak_gib=peak, gpu=torch.cuda.get_device_name(0), validation=val)
        rec["info"] = json.dumps(info)
        np.savez_compressed(out / f"stack_s{a.seed}_dx{dx}{a.tag}.npz", **rec)
        print(json.dumps(info), flush=True)
        del snaps, probe, E
        if dx == 60:
            del co
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
