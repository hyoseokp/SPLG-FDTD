"""Random 3D dielectric, same raw Yee observations and inverse step on A, B and C.

Use native indexed plane observations (as in DifferentiablePlaneSimulation)
to avoid the public plane API's additional interpolation and H samples.
This checks complete eager optimizations. Use benchmark_engines.py to time
the field kernels in isolation and for the published SiN Hodge comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import cuda_yee as reference
import torch
from benchmark_engines import MIB, elapsed, relative, stats
from torchfdtd import FieldMonitor, Monitor, Project, Region, Source
from torchfdtd.adjoint_spectrum import SpectralObservation
from torchfdtd.cuda_bootstrap import prepare_cuda_kernels
from torchfdtd.differentiable import AdjointOptions, DifferentiableSimulation
from torchfdtd.hodge import Fit, HodgeSimulation
from torchfdtd.hodge import cuda as integrated

N = 16
DX = 0.060
D = 0.42
IDENTITY = Fit((0.0,) * 6, (0.0,) * 6, D, 3.0, 5.0, 3.0)


def problem(dtype, thickness):
    width = N * DX
    boundary = {
        f"{axis}_{face}": {"kind": "periodic" if axis in "xy" else "pml" if thickness else "pec"}
        for axis in "xyz"
        for face in ("min", "max")
    }
    project = Project(
        region=Region(
            dimension="3d",
            size=(width, width, 56 * DX),
            mesh=DX,
            steps=164,
            pml_cells=thickness or 4,
            boundaries=boundary,
            backend="cuda",
            material_sampling="yee",
            cuda_kernel="fused",
            precision=str(dtype).split(".")[-1],
            courant_factor=D * math.sqrt(3),
            run_control={"divergence_check": False},
        ),
        sources=[
            Source(
                kind="plane",
                normal="z",
                size=(width, width, 0),
                center=(0, 0, -14 * DX),
                component="Ex",
                pulse="broadband",
                time_definition="wavelength",
                wavelength_start=0.48,
                wavelength_stop=0.68,
            )
        ],
        monitors=[
            FieldMonitor(
                normal="z",
                size=(width, width, 0),
                center=(0, 0, 14 * DX),
                record_fields=("Ex", "Ey"),
                record_flux=False,
                record_poynting=(),
                spectrum={
                    "sampling": "frequency",
                    "wavelength_start": 0.48,
                    "wavelength_stop": 0.68,
                    "frequency_points": 3,
                    "apodization": "none",
                },
            )
        ],
    )
    sim = HodgeSimulation.from_project(project, fit=IDENTITY)
    g = sim.grid
    if g.shape != (N, N, 56) or g.pml != thickness or (g.source_z, g.monitor_z) != (14, 42):
        raise RuntimeError("Unexpected project layout")
    # Only the placeholder changes. The observation below supplies the exact
    # same raw Yee indices used by the other two codes.
    project.monitors = [Monitor()]
    return project, sim


def native(project, sim):
    frequencies = [299792458.0e6 / v for v in sim.grid.wavelengths]
    observers = tuple(
        (name, (i, j, sim.grid.monitor_z), axis)
        for axis, name in enumerate(("Ex", "Ey"))
        for j in range(N)
        for i in range(N)
    )
    model = DifferentiableSimulation(project, AdjointOptions(checkpoints=5, backward_kernel="fused"))

    def run(epsilon):
        obs = SpectralObservation(epsilon, project.region, tuple(row[0] for row in observers), frequencies)
        obs.observers = observers
        result = model._run(epsilon, obs)
        # A integrates with exp(-i omega t) and seconds. B/C use the
        # conjugate convention and fs. Preserve every spatial sample.
        return result.fields.reshape(1, 3, 2, N, N).conj() * 1e15

    return run


def identity(module, sim):
    # The edge API takes inverse relative permittivity in z,y,x order.
    solver = module.CudaYee(sim.schedule(), None, None, chunk=16)

    def run(epsilon):
        z = epsilon.permute(2, 1, 0)[None].reciprocal()
        xy = torch.cat((z, z[:, -1:]), dim=1)
        return module.run_edges(solver, xy, xy, z)

    return run


def epsilon(logits):
    return 1 + torch.nn.functional.pad(2 * logits.sigmoid(), (24, 24))


def objective(y):
    # Fixed complex target so the derivative also depends on the DFT phase.
    return (y - (0.10 + 0.07j)).abs().square().mean()


def measure(name, create, sim, initial, repeat):
    gc.collect()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    x = initial.clone().requires_grad_()
    optimizer = torch.optim.Adam([x], lr=0.025, foreach=False)
    run, setup_ms = elapsed(create)
    start, ready, forward, backward, done = [torch.cuda.Event(enable_timing=True) for _ in range(5)]

    def iteration():
        with torch.no_grad():
            x.copy_(initial)
            for v in optimizer.state[x].values():
                if isinstance(v, torch.Tensor):
                    v.zero_()
        torch.cuda.synchronize()
        t0 = perf_counter()
        start.record()
        optimizer.zero_grad(set_to_none=True)
        e = epsilon(x)
        ready.record()
        y = run(e)
        forward.record()
        loss = objective(y)
        loss.backward()
        backward.record()
        optimizer.step()
        done.record()
        done.synchronize()
        wall = (perf_counter() - t0) * 1e3
        sample = {
            "iteration_ms": wall,
            "material_ms": start.elapsed_time(ready),
            "forward_ms": ready.elapsed_time(forward),
            "loss_backward_ms": forward.elapsed_time(backward),
            "adam_ms": backward.elapsed_time(done),
        }
        return sample, y.detach().cpu(), x.grad.detach().cpu(), float(loss.detach())

    first = iteration()[0]
    warm = iteration()[0]
    torch.cuda.reset_peak_memory_stats()
    measured = [iteration() for _ in range(repeat)]
    peak = (torch.cuda.max_memory_allocated() - base) / MIB
    medians = {key: median(a[0][key] for a in measured) for key in first}
    timing = stats(medians["forward_ms"], sim.grid)
    _, y, gradient, loss = measured[-1]
    row = dict(
        engine=name,
        setup_ms=setup_ms,
        first_iteration_ms=first["iteration_ms"],
        second_iteration_ms=warm["iteration_ms"],
        peak_allocated_MiB=peak,
        forward_GCell_s=timing["GCell_s"],
        forward_ns_per_cell_step=timing["ns_per_cell_step"],
        **medians,
        samples=[a[0] for a in measured],
        loss=loss,
    )
    if initial.dtype == torch.float64:
        direction = torch.randn(
            initial.shape, generator=torch.Generator().manual_seed(41), dtype=torch.float64
        )
        h = 1e-4
        predicted = float((gradient * direction).sum())
        with torch.no_grad():
            v = h * direction.to(initial.device)
            fd = float(
                (objective(run(epsilon(initial + v))) - objective(run(epsilon(initial - v)))) / (2 * h)
            )
        if abs(fd) < 1e-10 or not abs(predicted - fd) / abs(fd) < 2e-6:
            raise RuntimeError(f"{name}: directional derivative {predicted} disagrees with FD {fd}")
        row.update(
            directional=predicted, central_difference=fd, relative_fd_error=abs(predicted - fd) / abs(fd)
        )
    return row, y, gradient


def compare(dtype, thickness, repeat):
    project, sim = problem(dtype, thickness)
    # Generate the same structure on the CPU for both precisions and all boundaries.
    initial = torch.randn(N, N, 8, generator=torch.Generator().manual_seed(15), dtype=torch.float64).to(
        "cuda", dtype
    )
    rows, results = [], {}
    for name, create in (
        ("A", lambda: native(project, sim)),
        ("B", lambda: identity(reference, sim)),
        ("C", lambda: identity(integrated, sim)),
    ):
        row, field, grad = measure(name, create, sim, initial, repeat)
        results[name] = (field, grad)
        for other in ("A", "B"):
            if other not in results or name == other:
                continue
            f0, g0 = results[other]
            ef, eg = relative(field, f0), relative(grad, g0)
            row[f"relative_field_vs_{other}"] = ef
            row[f"relative_gradient_vs_{other}"] = eg
            # A has a different closure on the last plane beyond the PML.
            # The comparison with A is a boundary diagnostic in that case.
            tol = 1e-5 if dtype == torch.float32 else 1e-12
            if other == "A" and thickness:
                tol = max(tol, 2e-5 if thickness == 4 else 2e-8)
            if not (ef < tol and eg < tol):
                raise RuntimeError(f"{name} vs {other} field/gradient mismatch: {ef:g}, {eg:g}")
        print(
            dtype,
            thickness,
            name,
            row.get("relative_gradient_vs_A"),
            row.get("relative_fd_error"),
            flush=True,
        )
        rows.append(row)
    g = sim.grid
    return {
        "shape": g.shape,
        "steps": g.steps,
        "dx_um": g.dx,
        "dt_fs": g.dt_s * 1e15,
        "duration_fs": g.dt_s * g.steps * 1e15,
        "wavelengths_um": g.wavelengths,
        "source_z": g.source_z,
        "monitor_z": g.monitor_z,
        "pml": thickness,
        "dtype": str(dtype),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=7, help="Measured PEC iterations after two warmups")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.repeat < 3:
        parser.error("Requires CUDA and at least three repeats")
    torch.backends.cuda.matmul.allow_tf32 = False
    cp = prepare_cuda_kernels()
    # Native block DFTs use cuBLAS on the forward and autograd threads.
    # Prime both persistent workspaces before collecting per-solve peaks.
    base = torch.cuda.memory_allocated()
    for dtype in (torch.complex128, torch.complex64):
        a = torch.ones((3, 32), device="cuda", dtype=dtype, requires_grad=True)
        b = torch.ones((32, 2 * N * N), device="cuda", dtype=dtype)
        (grad,) = torch.autograd.grad((a @ b).real.sum(), a)
        del a, b, grad
    torch.cuda.synchronize()
    workspace = (torch.cuda.memory_allocated() - base) / MIB
    # Time only the common PEC problem for comparison. CPML samples are diagnostics.
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cupy": cp.__version__,
        "tf32": False,
        "persistent_dft_workspace_MiB": workspace,
        "repeat": args.repeat,
        "cases": [
            compare(dtype, pml, args.repeat if not pml else 1)
            for dtype in (torch.float64, torch.float32)
            for pml in (0, 4, 10)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="splg-adjoint-") as cache:
        os.environ["CUPY_CACHE_DIR"] = cache
        main()
