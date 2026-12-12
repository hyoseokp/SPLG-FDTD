"""Transfer the general network to the 48 held-out SiN stacks without retraining.
Use eps_SiN(lambda) in a separate nondispersive run per wavelength and read only that DFT channel.
Finite time windows and discrete pole fits can affect the comparison with broadband Lorentz runs.

Same layout, source, time window, orders and Richardson reference (computed with the Lorentz poles) as train_sin.evaluate.
  octants    classical model of train_sin.py, one run per wavelength (there, with poles: 0.2042)
  classical  classical model of train.py (edge-centred average)
  learned    correction network on it (the network trained on SiN, with poles: 0.0832; 20 nm grid: 0.1297)
  check20    20 nm grid, one run per wavelength, against the stored 20 nm run with poles (first CHECK stacks, 5 wavelengths)

usage: python sin_per_wavelength.py MODEL_DIR DATA_SIN OUT.json [STACKS CHECK] [--batch-wavelengths N]
Use models/L0 for the published general dielectric network. SPLG_ENGINE selects both grid solvers.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model")
parser.add_argument("data")
parser.add_argument("dst")
parser.add_argument("stacks", type=int, nargs="?", default=48)
parser.add_argument("check", type=int, nargs="?", default=2)
parser.add_argument("--batch-wavelengths", type=int, default=10, help="reduce to fit a smaller GPU")
args = parser.parse_args()
if args.stacks < 1 or args.check < 0 or args.batch_wavelengths < 1:
    parser.error("Use positive stack and wavelength counts and a non-negative check count")
model, data, dst = args.model, args.data, args.dst
stacks, check = args.stacks, args.check
sys.argv = sys.argv[:1]
os.environ["LH_LAMBDAS_NM"] = (CODE / "lambdas50.txt").read_text().strip()
os.environ["LH_PERIOD_NM"] = "2400"
sys.path.insert(0, str(CODE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_sin as ts  # noqa: E402  (installs the layout of the SiN stacks)
import sin  # noqa: E402
import common as cm  # noqa: E402
from engine import cu, paper_data  # noqa: E402
import metrics as mt  # noqa: E402
import tio2  # noqa: E402
import closure as cl  # noqa: E402
import solver as sv  # noqa: E402

LAM = np.array(cm.LAMBDAS_NM)
NF, CHUNK = len(LAM), args.batch_wavelengths
# Old shards may not include metadata. When available, check the physical
# schedule before comparing orders that happen to have the same shape.
for folder in data.split(","):
    try:
        sin.check_reference(folder, dict(sin.reference_schedule(ts.a.T_fs, ts.KEEP), plain=False))
    except ValueError as exc:
        parser.error(str(exc))

index = sin.n_sin(LAM)
valid = LAM >= sv.MIN_PPW * 60 * index
if not valid.all():
    warnings.warn(
        f"Replaying the paper spectrum. {(~valid).sum()} wavelengths fall below "
        f"{sv.MIN_PPW} cells per wavelength in SiN. Use 'valid' to select the resolved band.",
        stacklevel=1,
    )
EPS = torch.tensor(index ** 2, dtype=torch.float32, device="cuda")
net, st = cl.load_net(model)
if net is None:
    parser.error("Pass a network directory such as models/L0")
model_sha256 = hashlib.sha256((Path(model) / "last.pt").read_bytes()).hexdigest()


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
    cy = cu.CudaYee(paper_data(60, st, "cuda"), st["k0"], st["n0"])
    P = cy.g.nz + 1
    return cy, P, cu.run(cy, ts.vol_iso(P, cy.g.n, "cuda"))[0, :, 0].mean((-1, -2))


def fine():
    fit = json.load(open(CODE / "k0n0_fine_sin.json"))["20"]
    cy = cu.CudaYee(paper_data(20, fit, "cuda"), fit["k0"], fit["n0"])
    run = lambda e: cu.run_edges(cy, *[1 / tio2._edge_means(e.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2), 2, d)[None] for d in "xyz"])
    hom = torch.full(((cm.Z_HI_NM - cm.Z_LO_NM) // 20, 120, 120), cm.EPS_SIO2, device="cuda")
    return run, run(hom)[0, :, 0].mean((-1, -2))


def save(result):
    raw = json.dumps(result, allow_nan=False)
    path = Path(dst)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(raw + "\n", encoding="utf8", newline="\n")
    tmp.replace(path)


with torch.no_grad():
    rho, truth, o20, o10, seed, meta = ts.load(data)
    va = np.flatnonzero(seed % 10 == 0)[:stacks]
    if not len(va) or truth.shape[1] != NF:
        raise ValueError("Expected held-out SiN stacks (seed divisible by 10) at all 50 wavelengths")
    if len(np.unique(seed[va])) != len(va):
        raise ValueError("Duplicate held-out SiN seeds. Check for overlapping datasets.")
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
    out = dict(model=model, model_sha256=model_sha256, truth="richardson", lambdas=LAM.tolist(),
               valid=valid.tolist(), seed=seed[va].tolist(),
               stack=[meta[int(i)].get("stack", "?") for i in va],
               **{k: np.array(v).tolist() for k, v in R.items()})
    save(out)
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
        save(out)
print("ALL DONE", flush=True)
