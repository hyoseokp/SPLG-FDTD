"""Regenerate held-out structures of the general model (V2) and compare their transmitted orders with the stored ones.

docs/validation/general-v2-held-orders.npz holds four of the 120 held-out structures: the two media, the superstrate
index, the incident waves and the stored orders of the learned 60 nm grid (40 wavelengths, Ex and Ey, orders -6 to
6). The geometry follows from the seed. Each structure is rebuilt with splg and propagated with the per-pole solver.
The stored orders were computed with TF32 convolutions, the CUDA default of PyTorch. The report repeats the run
without them.

    python validate_v2.py --output held-v2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import solver as sv  # establish the legacy script import path first
import torch

# isort: split
import common as cm
import tio2
from pole_solver import PoleSolver
from splg import Closure

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "docs/validation/general-v2-held-orders.npz"
Z0 = (sv.PML + 120 + sv.GAP) // sv.VOX  # voxels below and above the device
# Largest difference relative to the largest stored order. TF32 rounding differs between GPU models.
TOLERANCE = 5e-3


def volume(net, rho, a, b, n_sup=1.0):
    """Voxels of the whole domain for the fraction rho (B, Z, n, n) of medium b in medium a: silica below the device
    and a nondispersive superstrate of index n_sup above. Returns eps_inf, the pole strengths and the device slab."""
    B, Z, n, _ = rho.shape
    eps = rho.new_empty(B, Z + 2 * Z0, n, n)
    s = rho.new_zeros(B, len(net.w2), Z + 2 * Z0, n, n)
    eps[:, :Z0], eps[:, Z0 + Z :] = cm.N_SIO2**2, n_sup**2
    eps[:, Z0 : Z0 + Z], s[:, :, Z0 : Z0 + Z] = net.mix(rho, a, b)
    return eps, s, (Z0, Z0 + Z)


@torch.no_grad()
def held(device="cuda"):
    """One row per stored structure: the largest difference of the regenerated orders, relative to the largest stored
    order, and the relative L2 difference."""
    data = np.load(FIXTURE)
    cases, stored = json.loads(str(data["cases"])), torch.as_tensor(data["learned"], device=device)
    sv.install()
    if not np.allclose(data["lam"], sv.LAM, rtol=1e-12):
        raise RuntimeError("The stored wavelengths differ from the study layout")
    net = Closure.from_pretrained("general").to(device)
    solver = PoleSolver(net.w2, net.m, device=device)
    rows = []
    for case, target in zip(cases, stored):
        rho, _ = tio2.random_tio2(case["seed"], cm.LAYER_NM, cm.PERIOD_NM // sv.VOX)
        eps, s, slab = volume(net, rho.float().to(device)[None], case["a"], case["b"], case["n_sup"])
        material = net(eps, s, slab=slab)
        profile = solver.profile([tuple(w) for w in case["waves"]])[None]
        strengths = None if material.dispersion is None else material.dispersion.values
        orders = solver.orders(solver.run(material.metric.octants, profile, strengths))[0]
        difference = orders - target
        rows.append(
            dict(
                set=case["set"],
                seed=case["seed"],
                a=case["a"],
                b=case["b"],
                stored_error=case["error"],
                max_difference=float(difference.abs().max() / target.abs().max()),
                l2_difference=float(difference.norm() / target.norm()),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runs = {}
    for tf32 in (True, False):
        torch.backends.cudnn.allow_tf32 = tf32
        runs["tf32" if tf32 else "ieee"] = held()
        for row in runs["tf32" if tf32 else "ieee"]:
            print("TF32 convolutions" if tf32 else "IEEE convolutions", row)
    weights = ROOT / "code/general/models/V2/last.pt"
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cupy=version("cupy-cuda12x"),
        torchfdtd=version("torchfdtd"),
        dtype="torch.float32",
        checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        tolerance=TOLERANCE,
        rows_tf32_convolutions=runs["tf32"],
        rows_ieee_convolutions=runs["ieee"],
    )
    if any(row["max_difference"] >= TOLERANCE for rows in runs.values() for row in rows):
        raise SystemExit("The regenerated orders differ from the stored ones by more than the tolerance")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
