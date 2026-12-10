"""The network of train.py on the 48 held-out SiN stacks of train_sin.py, with the dispersion of SiN taken
into account exactly: the response of a linear medium at one wavelength depends on the permittivity at that wavelength only, so every
wavelength has its own run with eps = eps_SiN(lambda) and is read at that wavelength alone. No retraining, no poles.

Same layout, source, time window, orders and Richardson reference (computed with the Lorentz poles) as train_sin.evaluate.
  octants    classical model of train_sin.py, one run per wavelength (there, with poles: 0.2042)
  classical  classical model of train.py (edge-centred average)
  learned    correction network on it (the network trained on SiN, with poles: 0.0832; 20 nm grid: 0.1297)
  check20    20 nm grid, one run per wavelength, against the stored 20 nm run with poles (first CHECK stacks, 5 wavelengths)

usage: python sin_per_wavelength.py MODEL_DIR DATA_SIN OUT.json [STACKS CHECK]"""
import json
import os
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
model, data, dst = sys.argv[1:4]
stacks, check = (int(v) for v in (sys.argv[4:6] or (48, 2)))
sys.argv = sys.argv[:1]
os.environ["LH_LAMBDAS_NM"] = (CODE / "lambdas50.txt").read_text().strip()
os.environ["LH_PERIOD_NM"] = "2400"
sys.path.insert(0, str(CODE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_sin as ts  # noqa: E402  (installs the layout of the SiN stacks)
import sin  # noqa: E402
import common as cm  # noqa: E402
import cuda_yee as cu  # noqa: E402
import metrics as mt  # noqa: E402
import tio2  # noqa: E402
import yee3d_torch as yt  # noqa: E402
import closure as cl  # noqa: E402
import solver as sv  # noqa: E402

LAM = np.array(cm.LAMBDAS_NM)
NF, CHUNK = len(LAM), 10
EPS = torch.tensor(sin.n_sin(LAM) ** 2, dtype=torch.float32, device="cuda")
c = torch.load(Path(model) / "last.pt", map_location="cuda")
net = cl.Closure().cuda()
net.load_state_dict(c["net"])
net.eval().requires_grad_(False)
st = c["stencils"]


def volume(rho, f):
    """Permittivity voxels (len(f), Z, 120, 120) of the whole domain at the wavelengths f."""
    Z, k0 = (cm.Z_HI_NM - cm.Z_LO_NM) // 20, -cm.Z_LO_NM // 20
    e = torch.full((len(f), Z, *rho.shape[1:]), cm.EPS_SIO2, device="cuda")
    e[:, k0:k0 + len(rho)] += rho[None] * (EPS[f] - cm.EPS_SIO2)[:, None, None, None]
    e[:, (sin.H_NM + sin.CLAD_NM - cm.Z_LO_NM) // 20:] = 1.0
    return e


def own(E, f, dx, ref):
    """Orders of sample i at wavelength f[i], (len(f), 2, K, K)."""
    i = torch.arange(len(f), device="cuda")
    o = mt.orders_native(E, dx) / ref[None, :, None, None, None]
    return mt.crop_orders(o, 2 * ts.KEEP + 1)[i, f]


def coarse():
    cy = cu.CudaYee(yt.Simulation(yt.Grid(60, st["dt"]), "cuda"), st["k0"], st["n0"])
    P = cy.g.nz + 1
    return cy, P, cu.run(cy, ts.vol_iso(P, cy.g.n, "cuda"))[0, :, 0].mean((-1, -2))


def fine():
    fit = json.load(open(CODE / "k0n0_fine_sin.json"))["20"]
    cy = cu.CudaYee(yt.Simulation(yt.Grid(20, fit["dt"]), "cuda"), fit["k0"], fit["n0"])
    run = lambda e: cu.run_edges(cy, *[1 / tio2._edge_means(e.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2), 2, d)[None] for d in "xyz"])
    hom = torch.full(((cm.Z_HI_NM - cm.Z_LO_NM) // 20, 120, 120), cm.EPS_SIO2, device="cuda")
    return run, run(hom)[0, :, 0].mean((-1, -2))


with torch.no_grad():
    rho, truth, o20, o10, seed, meta = ts.load(data)
    va = np.flatnonzero(seed % 10 == 0)[:stacks]
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 60, cm.LAMBDAS_NM)), 2 * ts.KEEP + 1).numpy()
    cy, P, ref = coarse()
    R = {k: [] for k in ("octants", "classical", "learned", "yee20")}
    t0 = time.time()
    for j, i in enumerate(va):
        r, t = rho[i].cuda().float(), truth[i:i + 1].cuda()
        o = {k: [] for k in ("octants", "classical", "learned")}
        for f in torch.arange(NF, device="cuda").split(CHUNK):
            e = volume(r, f)
            T = sv.classical(e, P)
            for k, X in (("octants", sv.octants(e, P)), ("classical", T), ("learned", net(e, T))):
                o[k].append(own(cu.run(cy, X.contiguous()), f, 60, ref))
        for k, v in o.items():
            R[k].append(mt.rel_error(torch.cat(v)[None], t, mask)[0].cpu().numpy())
        R["yee20"].append(mt.rel_error(o20[i:i + 1].cuda(), t, mask)[0].cpu().numpy())
        if j % 8 == 7 or j < 2 or j == len(va) - 1:
            print(j + 1, {k: round(float(np.mean(v)), 4) for k, v in R.items()}, f"{time.time() - t0:.0f} s", flush=True)
    out = dict(model=model, lambdas=LAM.tolist(), seed=seed[va].tolist(), stack=[meta[int(i)].get("stack", "?") for i in va],
               **{k: np.array(v).tolist() for k, v in R.items()})
    json.dump(out, open(dst, "w"))
    if check:
        del cy
        run, ref = fine()
        out["check20"] = []
        for i in va[:check]:
            for f in (2, 13, 25, 37, 47):
                F = torch.tensor([f], device="cuda")
                q = own(run(volume(rho[i].cuda().float(), F)[0]), F, 20, ref)
                p = o20[i, f].cuda()
                m = torch.as_tensor(mask[f], device="cuda")
                d = float((((q[0] - p).abs() ** 2 * m).sum() / (p.abs() ** 2 * m).sum()).sqrt())
                out["check20"].append([int(seed[i]), float(LAM[f]), d])
                print("20 nm, one run per wavelength against poles: seed", int(seed[i]), f"{LAM[f]:.0f} nm {d:.4f}", flush=True)
        json.dump(out, open(dst, "w"))
print("ALL DONE", flush=True)
