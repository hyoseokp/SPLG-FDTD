"""Compare original and integrated 60 nm fields with the same frozen waveguide modes.

The paper scripts solve each port eigenproblem in their own process. Here
we compute each port once and feed identical sources, octants and mode-
projection weights to both solvers. No precomputed fine-grid data needed.
"""

from __future__ import annotations

import argparse
import json
from copy import copy
from pathlib import Path

import cases
import closure
import reference_solver
import solver
import torch
import waveguide
from validate_l0 import MODEL, relative


@torch.no_grad()
def compare(name, case, ports, dtype):
    # Port caches sampled fields by spacing. Give each precision an empty
    # cache without solving the eigenproblem again.
    pi, po = map(copy, ports)
    network, fit = closure.load_net(MODEL)
    network.to(dtype=dtype)
    kwargs = {"dtype": dtype, "stencils": fit, "sponge_nm": 480}
    original = reference_solver.Solver(60, **kwargs)
    integrated = solver.Solver(60, **kwargs)
    source = pi.source(original)
    eps, cross = case[:2]
    row = {"name": name, "modes": po.count, "dtype": str(dtype).removeprefix("torch.")}
    tolerance = 1e-5 if dtype == torch.float32 else 1e-11

    def run(volume, net):
        e = volume[None].to(device=source.device, dtype=dtype)
        t = reference_solver.classical(e, original.g.nz + 1)
        material = t if net is None else net(e, t)
        return [engine.run(material, source) for engine in (original, integrated)]

    for label, net in (("classical", None), ("L0", network)):
        launch = run(cross[None].expand_as(eps), net)
        fields = run(eps, net)
        amplitudes = []
        for engine, straight, field in zip((original, integrated), launch, fields, strict=True):
            norm = pi.amplitudes(engine, straight)[0, :, 0]
            amplitudes.append(po.amplitudes(engine, field)[0] / norm[:, None])
        result = {
            "launch": relative(launch[1], launch[0]),
            "exit": relative(fields[1], fields[0]),
            "amplitudes": relative(amplitudes[1], amplitudes[0]),
        }
        if not all(0 <= v < tolerance for v in result.values()):
            raise RuntimeError(f"Waveguide mismatch in {name} / {label} / {dtype}: {result}")
        row[label] = result
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", choices=cases.NAMES, default=cases.NAMES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if solver.ENGINE != "torchfdtd" or not torch.cuda.is_available():
        parser.error("Use SPLG_ENGINE=torchfdtd with CUDA PyTorch and CuPy")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    cases.guide_install()
    rows = []
    for name in args.devices:
        case = cases.guide_case(name)
        ports = waveguide.Port(case[1], 1), waveguide.Port(case[2], case[3])
        if (ports[0].count, ports[1].count) != (1, case[3]):
            raise RuntimeError(f"Incomplete mode basis for {name}")
        for dtype in (torch.float32, torch.float64):
            row = compare(name, case, ports, dtype)
            rows.append(row)
            print(row, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
