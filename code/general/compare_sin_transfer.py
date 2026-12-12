"""Compare the published general and SiN checkpoints on identical dispersive stacks.

Use a sin_per_wavelength.py JSON and a train_sin.py evaluation directory
for each engine. Only NumPy is needed to verify and aggregate these files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
METHODS = ("classical_per_wave", "L0", "classical_poles", "SiN", "fine_20nm")
SEEDS = tuple(range(0, 480, 10))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_pair(wave, folder, seeds, hashes):
    general = json.loads(wave.read_text(encoding="utf8"))
    sin = json.loads((folder / "eval.json").read_text(encoding="utf8"))
    wavelengths = np.loadtxt(CODE / "lambdas50.txt", delimiter=",").tolist()
    for source, model in ((general, "L0"), (sin, "SiN")):
        if source.get("seed") != list(seeds) or source["lambdas"] != wavelengths:
            raise ValueError(f"Check the seed order and wavelengths of {model} in {wave} and {folder}")
        if source.get("model_sha256") != hashes[model] or source.get("truth") != "richardson":
            raise ValueError(f"Expected the published {model} checkpoint and Richardson target")
    # The first eight wavelengths of the exact paper grid fall below 3.5 cells in bulk SiN.
    mask = np.array(general["valid"])
    if mask.dtype != bool or not np.array_equal(mask, np.arange(50) >= 8):
        raise ValueError("Unexpected 60 nm resolution mask")
    with np.load(folder / "eval_raw.npz", allow_pickle=False) as z:
        arrays = np.array(
            [general["classical"], general["learned"], z["classical_60nm"], z["learned"], z["yee20"]],
            dtype=np.float64,
        )
        np.testing.assert_allclose(z["yee20"], general["yee20"], rtol=1e-5, atol=5e-7)
        families = z["families"].tolist()
    if arrays.shape != (len(METHODS), len(seeds), 50) or len(families) != len(seeds):
        raise ValueError("Expected one spectrum and family per stack")
    if general["stack"] != [family.split("-")[0] for family in families]:
        raise ValueError("The two checkpoint evaluations used different stack types")
    if not np.isfinite(arrays).all() or np.min(arrays) < 0:
        raise ValueError("Relative errors must be finite and non-negative")
    return arrays, mask, families, general.get("check20", [])


def summarize(arrays, seeds, selected):
    averages = arrays[:, :, selected].mean(axis=2)
    classical, l0, pole, sin, fine = averages
    return {
        "wavelengths": int(selected.sum()),
        "mean_error": dict(zip(METHODS, averages.mean(axis=1).tolist(), strict=True)),
        "L0_better_than_classical": int((l0 < classical).sum()),
        "L0_better_than_fine": int((l0 < fine).sum()),
        "L0_no_improvement_seeds": np.asarray(seeds)[l0 >= classical].tolist(),
        "SiN_better_than_classical_poles": int((sin < pole).sum()),
        "SiN_better_than_L0": int((sin < l0).sum()),
        "SiN_better_than_fine": int((sin < fine).sum()),
        "device_means": averages.T.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for engine in ("reference", "torchfdtd"):
        parser.add_argument(
            f"--{engine}", type=Path, required=True, nargs=2, metavar=("WAVE_JSON", "SIN_DIR")
        )
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique held-out seeds")
    hashes = {
        "L0": sha(CODE / "general/models/L0/last.pt"),
        "SiN": sha(CODE / "_closure_sin/closure.pt"),
    }
    b, valid, families, check_b = read_pair(*args.reference, args.seeds, hashes)
    c, _, new_families, check_c = read_pair(*args.torchfdtd, args.seeds, hashes)
    if families != new_families:
        raise ValueError("Stack families differ between solvers")
    np.testing.assert_allclose(b, c, rtol=1e-5, atol=2e-6)
    np.testing.assert_allclose(check_b, check_c, rtol=1e-5, atol=2e-6)
    delta = np.max(np.abs(b - c), axis=(1, 2))
    result = {
        "model_sha256": hashes,
        "seed": args.seeds,
        "family": families,
        "device_mean_columns": METHODS,
        "max_absolute_error_difference_BC": dict(zip(METHODS, delta.tolist(), strict=True)),
        "all": summarize(c, args.seeds, np.ones_like(valid)),
        "resolved": summarize(c, args.seeds, valid),
        "fine_spot_checks": check_c,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    for band in ("all", "resolved"):
        print(band, len(args.seeds), result[band]["mean_error"])


if __name__ == "__main__":
    main()
