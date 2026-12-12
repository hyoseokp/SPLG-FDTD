"""Compare the published L0 model on the paper's held-out dielectric structures.

Generate the three sets with gen_data.py. Run this file with the integrated
engine selected. The original solver is imported independently in this process.
Use --cpu-materials without a dataset to check L0 tensors without field solves.
--precision selects the coarse solve and CNN arithmetic. The fine-grid data
and trained parameters were stored in single precision. --orders retains
complex classical and public L0 outputs for independent postprocessing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import solver as sv  # establish the legacy script import path first
import torch

# isort: split
import closure
import reference_solver as paper
import structures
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
def evaluate(sample, original, integrated, model, packaged, saved=None, *, preparation_dtype=None):
    eps = sample["eps"][None].to(device="cuda", dtype=original.dtype)
    n_hi = sample["meta"]["n_hi"]
    complex_dtype = torch.complex128 if original.dtype == torch.float64 else torch.complex64
    target = sample["o"][None].to(device="cuda", dtype=complex_dtype)
    source = original.profile(sample["waves"])[None]
    torch.testing.assert_close(integrated.profile(sample["waves"])[None], source, rtol=0, atol=0)

    def orders(solver, tensors):
        return solver.orders(solver.run(tensors, source))

    # Fixed inputs isolate the field loop. Rebuilding via the packaged model
    # also tests the shared training quadrature and the default loader.
    material_input = eps if preparation_dtype is None else eps.to(preparation_dtype)
    t = paper.classical(material_input, original.g.nz + 1).to(eps.dtype)
    learned = model(eps, t)
    public = packaged(eps, preparation_dtype=preparation_dtype).metric.octants
    results = {
        "fine_20nm": sample["o20"][None].to(device="cuda", dtype=complex_dtype),
        "classical_B": orders(original, t),
        "classical_C": orders(integrated, t),
        "L0_B": orders(original, learned),
        "L0_C": orders(integrated, learned),
        "L0_package": orders(integrated, public),
    }
    errors = {}
    for key, output in results.items():
        e, valid = sv.rel_error(output, target, [n_hi])
        if output.dtype != complex_dtype or not torch.isfinite(output).all():
            raise RuntimeError(f"Unexpected order precision or nonfinite field for {sample['seed']} ({key})")
        if not valid.any() or not torch.isfinite(e[valid]).all():
            raise RuntimeError(f"Invalid diffraction data for {sample['seed']} ({key})")
        errors[key] = e[valid].mean().item()

    parity = {
        "classical_BC": relative(results["classical_C"], results["classical_B"]),
        "L0_BC": relative(results["L0_C"], results["L0_B"]),
        "package_vs_B": relative(results["L0_package"], results["L0_B"]),
        "octants_vs_B": relative(public, learned),
    }
    tolerance = 1e-11 if original.dtype == torch.float64 else 1e-5
    if not (max(parity["classical_BC"], parity["L0_BC"]) < tolerance):
        raise RuntimeError(f"Matched solver disagreement for {sample['seed']}: {parity}")
    if not (parity["octants_vs_B"] < tolerance / 10 and parity["package_vs_B"] < tolerance):
        raise RuntimeError(f"Independent preparation disagreement for {sample['seed']}: {parity}")
    if saved is not None:
        # Store every order before masking so metrics can be audited on CPU.
        saved["seed"].append(sample["seed"])
        saved["valid"].append(valid[0].cpu().numpy())
        saved["classical"].append(results["classical_C"][0].cpu().numpy())
        saved["L0"].append(results["L0_package"][0].cpu().numpy())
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


@torch.no_grad()
def cpu_materials(groups, count, dtype=torch.float32):
    """Regenerate the input geometry, admit the metric and check its spectrum independently."""
    from splg.cholesky import _mat
    from torchfdtd.hodge import HodgeSimulation

    model = Closure.from_pretrained("general").to(dtype=dtype)
    rows = []
    for group in groups:
        for seed in range(FIRST[group], FIRST[group] + count):
            eps, _, meta = structures.device(seed, group)
            eps = eps.to(dtype=dtype)
            material = model(eps[None])
            wavelengths = tuple(v / 1000 for v in sv.LAM if v >= sv.MIN_PPW * 60 * meta["n_hi"])
            grid = material.grid(1190, wavelengths)
            sim = HodgeSimulation(grid, torch.zeros(grid.steps, dtype=eps.dtype))
            scales, pairs, upper = material.metric.assemble(sim)
            if not all(torch.isfinite(v).all() for v in (*scales, pairs)):
                raise RuntimeError(f"Nonfinite operator at seed {seed}")
            tensor = material.metric.octants.movedim(3, -1).contiguous().double()
            eigenvalues = torch.linalg.eigvalsh(_mat(tensor))
            low, high = eigenvalues.aminmax()
            if not (0 < low <= high < upper):
                raise RuntimeError(f"Octant spectrum outside the admitted range at seed {seed}")
            rows.append(
                {
                    "seed": seed,
                    "group": group,
                    "valid_frequencies": len(wavelengths),
                    "min_eig": low.item(),
                    "max_eig": high.item(),
                    "upper_bound": upper,
                }
            )
            print(group, seed, low.item(), high.item(), flush=True)
    return {
        "model_sha256": hashlib.sha256((MODEL / "last.pt").read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
        "device": "cpu",
        "dtype": str(dtype).removeprefix("torch."),
        "eigensolve_dtype": "float64",
        "field_solves": 0,
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument(
        "--cpu-materials", action="store_true", help="check metrics only, without DATA or CUDA"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--orders", type=Path, help="optional .npz for unmasked complex orders (CUDA)")
    parser.add_argument(
        "--fp64-preparation", action="store_true", help="prepare classical inputs in double for FP32 CUDA"
    )
    parser.add_argument("--groups", nargs="+", choices=tuple(FIRST), default=list(FIRST))
    parser.add_argument("--count", type=int, default=20, help="first 1 to 20 seeds per group")
    args = parser.parse_args()
    if not 1 <= args.count <= 20 or len(set(args.groups)) != len(args.groups):
        parser.error("Use unique groups and 1 to 20 structures per group")
    if args.fp64_preparation and (args.cpu_materials or args.precision != "float32"):
        parser.error("CPU L0 and float64 already use double preparation")
    if args.orders is not None:
        if args.orders.suffix.lower() != ".npz" or args.orders.resolve() == args.output.resolve():
            parser.error("Use a separate .npz file for --orders")
        if args.cpu_materials:
            parser.error("--cpu-materials does not produce field orders")
    sv.install()
    if args.cpu_materials:
        if args.data is not None:
            parser.error("Omit DATA for --cpu-materials, which regenerates the geometry")
        report = cpu_materials(args.groups, args.count, getattr(torch, args.precision))
    else:
        if args.data is None or sv.ENGINE != "torchfdtd" or not torch.cuda.is_available():
            parser.error(
                "Provide DATA with SPLG_ENGINE=torchfdtd, CUDA PyTorch and CuPy, or use --cpu-materials"
            )
        report = compare_fields(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )


def compare_fields(args):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    dtype = getattr(torch, args.precision)
    model, fit = closure.load_net(MODEL)
    model = model.to(dtype=dtype)
    packaged = Closure.from_pretrained("general").to(device="cuda", dtype=dtype)
    torch.testing.assert_close(packaged.net.state_dict(), model.state_dict(), rtol=0, atol=0)
    original = paper.Solver(60, dtype=dtype, stencils=fit)
    integrated = sv.Solver(60, dtype=dtype, stencils=fit)
    saved = None if args.orders is None else {k: [] for k in ("seed", "valid", "classical", "L0")}
    report = {
        "model_sha256": hashlib.sha256((MODEL / "last.pt").read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "dtype": str(dtype).removeprefix("torch."),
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
    preparation_dtype = torch.float64 if args.fp64_preparation else None
    if args.fp64_preparation:
        report["preparation_dtype"] = "float64"
    all_rows = []
    for group in args.groups:
        rows = []
        for sample in held(args.data, group, args.count):
            row = evaluate(
                sample, original, integrated, model, packaged, saved, preparation_dtype=preparation_dtype
            )
            rows.append(row)
            print(group, row["seed"], row["errors"]["L0_package"], row["relative_L2"], flush=True)
        report["groups"][group] = {**summarize(rows), "samples": rows}
        print(group, summarize(rows), flush=True)
        all_rows.extend(rows)
    report["overall"] = summarize(all_rows)
    if saved is not None:
        args.orders.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.orders.with_name("." + args.orders.name + ".tmp.npz")
        np.savez_compressed(
            tmp,
            wavelengths_nm=sv.LAM,
            model_sha256=report["model_sha256"],
            preparation_dtype=report.get("preparation_dtype", report["dtype"]),
            **saved,
        )
        tmp.replace(args.orders)
    return report


if __name__ == "__main__":
    main()
