"""Compare the published L0 model on the paper's held-out dielectric structures.

Generate the three sets with gen_data.py. Run this file with the integrated
engine selected. The original solver is imported independently in this process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import solver as sv  # establish the legacy script import path first
import torch

# isort: split
import closure
import reference_solver as paper
import train
from splg import Closure

FIRST = {"train": 900000, "gap": 910000, "si": 920000}
MODEL = Path(__file__).parent / "models" / "L0"


def held(data, group, count):
    """Require the canonical prefix, with no duplicates or substituted devices."""
    first = FIRST[group]
    samples = train.load(data, group, True)
    expected = list(range(first, first + count))
    rows = sorted((b for b in samples if b["seed"] in expected), key=lambda b: b["seed"])
    if [b["seed"] for b in rows] != expected:
        raise ValueError(f"Expected one {group} device per seed from {first} through {expected[-1]}")
    return rows


def relative(output, baseline):
    return (output - baseline).norm().item() / max(baseline.norm().item(), 1e-30)


@torch.no_grad()
def evaluate(sample, original, integrated, model, packaged):
    eps = sample["eps"][None].cuda().float()
    n_hi = sample["meta"]["n_hi"]
    target = sample["o"][None].cuda()
    source = original.profile(sample["waves"])[None]
    torch.testing.assert_close(integrated.profile(sample["waves"])[None], source, rtol=0, atol=0)

    def orders(solver, tensors):
        return solver.orders(solver.run(tensors, source))

    # Fixed inputs isolate the field loop. Rebuilding via the packaged model
    # also tests the shared training quadrature and the default loader.
    t = paper.classical(eps, original.g.nz + 1)
    learned = model(eps, t)
    public = packaged(eps).metric.octants
    results = {
        "fine_20nm": sample["o20"][None].cuda(),
        "classical_B": orders(original, t),
        "classical_C": orders(integrated, t),
        "L0_B": orders(original, learned),
        "L0_C": orders(integrated, learned),
        "L0_package": orders(integrated, public),
    }
    errors = {}
    for key, output in results.items():
        e, valid = sv.rel_error(output, target, [n_hi])
        if not valid.any() or not torch.isfinite(e[valid]).all():
            raise RuntimeError(f"Invalid diffraction data for {sample['seed']} ({key})")
        errors[key] = e[valid].mean().item()

    parity = {
        "classical_BC": relative(results["classical_C"], results["classical_B"]),
        "L0_BC": relative(results["L0_C"], results["L0_B"]),
        "package_vs_B": relative(results["L0_package"], results["L0_B"]),
        "octants_vs_B": relative(public, learned),
    }
    if not (max(parity["classical_BC"], parity["L0_BC"]) < 1e-5):
        raise RuntimeError(f"Matched solver disagreement for {sample['seed']}: {parity}")
    if not (parity["octants_vs_B"] < 1e-6 and parity["package_vs_B"] < 1e-5):
        raise RuntimeError(f"Independent preparation disagreement for {sample['seed']}: {parity}")
    return {
        "seed": sample["seed"],
        "family": sample["meta"]["family"],
        "n_hi": n_hi,
        "incident_waves": len(sample["waves"]),
        "valid_frequencies": int(valid.sum()),
        "errors": errors,
        "relative_L2": parity,
    }


def summarize(rows):
    return {
        "count": len(rows),
        "mean_error": {k: mean(r["errors"][k] for r in rows) for k in rows[0]["errors"]},
        "max_relative_L2": {k: max(r["relative_L2"][k] for r in rows) for k in rows[0]["relative_L2"]},
        "improved_over_classical": sum(r["errors"]["L0_package"] < r["errors"]["classical_C"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=tuple(FIRST), default=list(FIRST))
    parser.add_argument("--count", type=int, default=20, help="first 1 to 20 seeds per group")
    args = parser.parse_args()
    if sv.ENGINE != "torchfdtd" or not torch.cuda.is_available():
        parser.error("Use SPLG_ENGINE=torchfdtd, CUDA PyTorch and CuPy")
    if not 1 <= args.count <= 20 or len(set(args.groups)) != len(args.groups):
        parser.error("Use unique groups and 1 to 20 structures per group")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    sv.install()
    model, fit = closure.load_net(MODEL)
    packaged = Closure.from_pretrained("general").cuda()
    torch.testing.assert_close(packaged.net.state_dict(), model.state_dict(), rtol=0, atol=0)
    original = paper.Solver(60, stencils=fit)
    integrated = sv.Solver(60, stencils=fit)
    report = {
        "model_sha256": hashlib.sha256((MODEL / "last.pt").read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "dtype": "float32",
        "tf32": False,
        "shape": [integrated.n, integrated.n, integrated.g.nz],
        "dx_nm": 60,
        "courant": fit["dt"],
        "steps": integrated.g.steps,
        "duration_fs": integrated.g.steps * integrated.g.dt_s * 1e15,
        "pml_profile": "symmetric",
        "pml_cells": sv.PML // 60,
        "source_z": integrated.g.spec["k_src"],
        "monitor_z": integrated.g.spec["k_mon"],
        "order_radius": sv.KEEP,
        "minimum_ppw": sv.MIN_PPW,
        "wavelengths_nm": sv.LAM.tolist(),
        "groups": {},
    }
    all_rows = []
    for group in args.groups:
        rows = []
        for sample in held(args.data, group, args.count):
            row = evaluate(sample, original, integrated, model, packaged)
            rows.append(row)
            print(group, row["seed"], row["errors"]["L0_package"], row["relative_L2"], flush=True)
        report["groups"][group] = {**summarize(rows), "samples": rows}
        print(group, summarize(rows), flush=True)
        all_rows.extend(rows)
    report["overall"] = summarize(all_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
