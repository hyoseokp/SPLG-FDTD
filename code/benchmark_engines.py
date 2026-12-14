"""Matched Yee/Hodge field loops and SiN or L0 inverse-design iterations on one CUDA GPU.

Run outside pytest so CPU and GPU reservations do not interact with other tests.
The original solver is imported directly, regardless of SPLG_ENGINE.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import numpy as np
import torch

import cuda_yee as reference
from splg import Closure
from torchfdtd import Region
from torchfdtd.boundaries import YeeGrid
from torchfdtd.cuda_bootstrap import prepare_cuda_kernels
from torchfdtd.cuda_kernels import FusedYeeCUDA
from torchfdtd.hodge import HodgeGrid, HodgeSimulation, GENERAL
from torchfdtd.hodge import cuda as integrated


LAM = (0.520, 0.580, 0.650)
INDEX = 1.5
DX = 0.060
MIB = 2**20


def elapsed(fn):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (perf_counter() - start) * 1e3


def pulse(g, dtype):
    t = torch.arange(g.steps, dtype=torch.float64, device="cuda") - 32
    return (torch.cos(2 * math.pi * g.dx * g.courant * t / 0.580) * torch.exp(-((t / 10) ** 2))).to(dtype)


def stats(ms, g):
    count = math.prod(g.shape) * g.steps
    return dict(ms=ms, ns_per_cell_step=ms * 1e6 / count, GCell_s=count / (ms * 1e6))


def relative(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def inverse_epsilon(sim, slab):
    """The same node-aligned dielectric distribution for all three layouts."""
    if slab is None:
        return tuple(sim.wave.new_full((s[1],), 1 / INDEX**2) for s in sim.grid.edge_shapes())
    start, stop = slab
    xy = sim.wave.new_ones(sim.grid.nz + 1)
    z = sim.wave.new_ones(sim.grid.nz)
    xy[start + 1 : stop] = 1 / INDEX**2
    # Arithmetic tangential average at an interface on a z node.
    if start != stop:
        xy[start] = xy[stop] = 2 / (1 + INDEX**2)
    z[start:stop] = 1 / INDEX**2
    return xy, xy, z


def native_step(sim, acc, slab=None):
    """A. Native fused steps, exact lower PEC and implicit upper PEC at z=nz."""
    import fdtd

    g = sim.grid
    precision = str(sim.dtype).split(".")[-1]
    boundary = {
        axis + "_" + face: dict(kind="pec" if axis == "z" else "periodic")
        for axis in "xyz"
        for face in ("min", "max")
    }
    r = Region(
        dimension="3d",
        size=tuple(v * g.dx for v in g.shape),
        mesh=g.dx,
        steps=g.steps,
        courant_factor=g.courant * math.sqrt(3),
        backend="cuda",
        precision=precision,
        boundaries=boundary,
        material_sampling="yee",
    )
    if tuple(r.shape) != g.shape or not math.isclose(r.time_step, g.dt_s, rel_tol=1e-12):
        raise RuntimeError("Native grid and schedule disagree")
    previous_dtype = torch.get_default_dtype()
    fdtd.set_backend("torch.cuda." + precision)
    fdtd.backend.float = sim.dtype
    try:
        grid = YeeGrid(r)
        grid.material_states = []
        for component, profile in enumerate(inverse_epsilon(sim, slab)):
            grid.inverse_permittivity[..., component].copy_(profile[: g.nz])
        impl, initialize_ms = elapsed(lambda: FusedYeeCUDA(grid))
    finally:
        fdtd.set_backend("numpy")
        torch.set_default_dtype(previous_dtype)
    if grid.E.dtype != sim.dtype:
        raise RuntimeError("Incorrect native field precision")

    def advance(km):
        plane = grid.E[:, :, km, :2].permute(2, 1, 0)
        for k in range(g.steps):
            impl.update_E()
            grid.E[:, :, g.source_z, 0].add_(sim.wave[k])
            acc[0].addcmul_(sim.dft[k, :, :, None, None, None], plane[None, None])
            impl.update_H()

    def reset():
        grid.E.zero_()
        grid.H.zero_()
        acc.zero_()

    return advance, reset, initialize_ms


def nonlocal_step(sim, acc, module, corrected, slab=None):
    """B/C. Same SoA layout, sequence and precision, including the identity control."""
    pair = (GENERAL.k0, GENERAL.n0) if corrected else (None, None)
    data = sim.schedule()
    cy, initialize_ms = elapsed(lambda: module.CudaYee(data, *pair))
    state, buf = cy.new_state(1), cy.buffers(1)
    scales = tuple(
        a.sqrt()[None, :, None, None].expand(s).contiguous()
        for a, s in zip(inverse_epsilon(sim, slab), sim.grid.edge_shapes())
    )

    def advance(km):
        cy.g.spec["k_mon"] = km
        for k in range(sim.grid.steps):
            cy.step(state, k, scales, None, "x", acc, buf)

    def reset():
        for v in state.values():
            v.zero_()
        acc.zero_()

    return advance, reset, initialize_ms


@torch.no_grad()
def measure_forward(sim, name, module, corrected, repeat, slab=None):
    g = sim.grid
    n, ny, nz = g.shape
    gc.collect()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    acc = sim.wave.new_zeros((1, len(LAM), 2, 2, ny, n))

    def build():
        return (
            native_step(sim, acc, slab)
            if module is None
            else nonlocal_step(sim, acc, module, corrected, slab)
        )

    (advance, reset, init_ms), setup = elapsed(build)

    def run():
        advance(g.monitor_z)

    def capture():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        return graph

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        reset()
        _, warmup = elapsed(run)
        baseline = acc.clone()
    torch.cuda.current_stream().wait_stream(side)
    graph, capture_ms = elapsed(capture)
    reset()
    graph.replay()
    torch.testing.assert_close(acc, baseline)
    del baseline
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    gpu, wall = [], []
    for _ in range(repeat):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        reset()
        torch.cuda.synchronize()
        clock = perf_counter()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        gpu.append(start.elapsed_time(end))
        wall.append((perf_counter() - clock) * 1e3)
    memory = (torch.cuda.max_memory_allocated() - base) / MIB

    def result():
        return torch.complex(acc[0, :, 0], acc[0, :, 1]).cpu()

    y = result()
    # Untimed reference solves for the propagation phase or complex
    # transmission. The latter uses the same monitor with the film removed.
    k0 = 2 * np.pi / np.array(LAM)
    reset()
    if slab is None:
        near = g.source_z + 7
        advance(near)
        expected = np.exp(1j * k0 * INDEX * DX * (g.monitor_z - near))
    else:
        vacuum = (g.source_z, g.source_z)
        # Use the same descriptor with zero film thickness.
        ref, clear, _ = (
            native_step(sim, acc, vacuum)
            if module is None
            else nonlocal_step(sim, acc, module, corrected, vacuum)
        )
        clear()
        ref(g.monitor_z)
        optical = k0 * DX * (slab[1] - slab[0])
        expected = np.exp(-1j * optical) / (
            np.cos(INDEX * optical) - 0.5j * (INDEX + 1 / INDEX) * np.sin(INDEX * optical)
        )
    incident = result()
    ratio = (y[:, 0].mean((-1, -2)) / incident[:, 0].mean((-1, -2))).numpy()
    phase_error = np.angle(ratio / expected)
    row = dict(
        engine=name,
        operator="Hodge" if corrected else "Yee",
        **stats(median(gpu), g),
        setup_including_init_ms=setup,
        kernel_init_ms=init_ms,
        warmup_ms=warmup,
        capture_ms=capture_ms,
        wall_ms=median(wall),
        peak_allocated_MiB=memory,
        relative_complex_error=float(np.linalg.norm(ratio - expected) / np.linalg.norm(expected)),
        phase_error_rad=phase_error.tolist(),
        mean_abs_phase_rad=float(abs(phase_error).mean()),
        gpu_samples_ms=gpu,
    )
    # Count one visit per array per pass, ignoring aliasing, z endpoints,
    # stencils' cache hits/misses, source, monitor and boundaries. This is
    # algorithmic throughput, not measured DRAM traffic.
    words = 21 if module is None else 33
    row["logical_GBs"] = words * sim.wave.element_size() * row["GCell_s"]
    return row, y


def forward(dtype, width, repeat, film=False):
    slab = (62, 68) if film else None
    g = (
        HodgeGrid((width, width, 144), DX, 220, 50, 78, LAM)
        if film
        else HodgeGrid((width, width, 96), DX, 144, 29, 47, LAM)
    )
    sim = HodgeSimulation(g, pulse(g, dtype), engine="cuda")
    rows = []
    for corrected in (False, True):
        baseline, paper = None, None
        for name, module in (("A", None), ("B", reference), ("C", integrated)):
            if corrected and module is None:
                continue
            row, y = measure_forward(sim, name, module, corrected, repeat, slab)
            if baseline is None:
                baseline = y
            row["relative_field_vs_first"] = relative(y, baseline)
            if name == "B":
                paper = y
            if name == "C":
                row["relative_field_vs_B"] = relative(y, paper)
            if not row["relative_field_vs_first"] < (4e-6 if dtype == torch.float32 else 2e-12):
                raise RuntimeError("Same-operator forward mismatch")
            print(dtype, name, row["operator"], stats(row["ms"], g), flush=True)
            rows.append(row)
    return dict(
        dtype=str(dtype),
        shape=g.shape,
        dx_um=DX,
        steps=g.steps,
        dt_fs=g.dt_s * 1e15,
        duration_fs=g.steps * g.dt_s * 1e15,
        index=INDEX,
        wavelengths_um=LAM,
        source_z=g.source_z,
        monitor_z=g.monitor_z,
        slab_planes=slab,
        untimed_phase_plane_z=None if film else g.source_z + 7,
        rows=rows,
    )


@torch.enable_grad()
def measure_inverse(
    dtype,
    width,
    repeat,
    module,
    *,
    model="sin",
    public=False,
    graph=True,
    checkpoint=False,
    preparation_dtype=None,
):
    """Time a real trajectory, including a common released network and Adam.

    B and C use the same low-level plane interface. The additional public
    path includes physical admission, also repeated after each design update.
    """
    from torchfdtd.hodge import CUDAOptions

    gc.collect()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    gen = torch.Generator(device="cuda").manual_seed(391)
    logits = (
        torch.randn(1, 18, width * 3, width * 3, generator=gen, device="cuda", dtype=dtype) * 0.8
    ).requires_grad_()

    def volume():
        rho = logits.sigmoid()
        if model == "sin":
            return rho
        # L0 takes the entire box. Centre the same 18-voxel design in air
        # with 23 coarse cells on each side. Maximum physical index 2.2.
        return 1 + torch.nn.functional.pad((2.2**2 - 1) * rho, (0, 0, 0, 0, 69, 69))

    def setup():
        net = Closure.from_pretrained("general-l0" if model == "general" else model).to("cuda", dtype)
        with torch.no_grad():
            sample = net(volume(), preparation_dtype=preparation_dtype)
            grid = sample.grid(256, LAM)
            sim = HodgeSimulation(grid, pulse(grid, dtype), engine="cuda")
            cy = module.CudaYee(sim.schedule(), sample.fit.k0, sample.fit.n0)
            if sample.poles is not None:
                cy.set_poles(sample.poles.coefficients, sample.poles.m)
            cy.graph = graph
        optimizer = torch.optim.Adam([logits], lr=0.025, foreach=False)
        return net, grid, sim, cy, optimizer

    (net, g, sim, cy, optimizer), setup_ms = elapsed(setup)
    active = (14, 28) if model == "sin" else None
    reverse = None if checkpoint else module.interior_interval(cy)
    if module is reference:
        reference.GRAPH = graph
    options = CUDAOptions(reverse, trace="device", graph=graph, active=active)
    # Mark just the CNN within material assembly and the whole differentiable step.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
    begin, cnn0, cnn1, ready, propagated, backward, done = events
    net.net.register_forward_pre_hook(lambda m, inputs: cnn0.record())
    net.net.register_forward_hook(lambda m, inputs, y: cnn1.record())

    initial = logits.detach().clone()

    def iteration():
        # Start each timed step at the same design and moment estimates.
        # Long optimizing trajectories are compared separately in design_lens_d4.
        with torch.no_grad():
            logits.copy_(initial)
            for value in optimizer.state[logits].values():
                if isinstance(value, torch.Tensor):
                    value.zero_()
        torch.cuda.synchronize()
        start = perf_counter()
        begin.record()
        optimizer.zero_grad(set_to_none=True)
        material = net(volume(), preparation_dtype=preparation_dtype)
        ready.record()
        if public:
            y = sim.run(metric=material.metric, poles=material.poles, cuda=options)
        else:
            y = module.run(
                cy,
                material.metric.octants,
                W=None if material.poles is None else material.poles.weights,
                pol="x",
                reverse=reverse,
                trace="device",
                active=active,
            )
        propagated.record()
        # Coherent transmission of the zeroth diffraction order.
        loss = -y[:, :, 0].mean((-1, -2)).abs().square().mean()
        loss.backward()
        backward.record()
        optimizer.step()
        done.record()
        done.synchronize()
        wall = (perf_counter() - start) * 1e3
        values = dict(
            iteration_ms=wall,
            gpu_iteration_ms=begin.elapsed_time(done),
            material_ms=begin.elapsed_time(ready),
            cnn_ms=cnn0.elapsed_time(cnn1),
            forward_ms=ready.elapsed_time(propagated),
            loss_backward_ms=propagated.elapsed_time(backward),
            adam_ms=backward.elapsed_time(done),
        )
        return values, y.detach().cpu(), logits.grad.detach().cpu(), float(loss.detach())

    warmup = iteration()[0]
    second = iteration()[0]
    torch.cuda.reset_peak_memory_stats()
    measured = [iteration() for _ in range(repeat)]
    peak = (torch.cuda.max_memory_allocated() - base) / MIB
    medians = {key: median(a[0][key] for a in measured) for key in measured[0][0]}
    times = stats(medians["forward_ms"], g)
    row = dict(
        engine="B" if module is reference else "C",
        public=public,
        graph=graph,
        storage="checkpoint" if checkpoint else "reverse",
        setup_ms=setup_ms,
        first_iteration_ms=warmup["iteration_ms"],
        second_iteration_ms=second["iteration_ms"],
        peak_allocated_MiB=peak,
        forward_GCell_s=times["GCell_s"],
        forward_ns_per_cell_step=times["ns_per_cell_step"],
        **medians,
        iteration_samples_ms=[a[0]["iteration_ms"] for a in measured],
        phase_samples_ms={k: [a[0][k] for a in measured] for k in medians if k != "iteration_ms"},
        loss=[a[3] for a in measured],
    )
    if not checkpoint:
        # The maximum residual field after the final backward, initial state zero.
        solver = sim._cuda[1] if public else cy
        if hasattr(solver, "last_drift"):
            row["reverse_drift"] = float(solver.last_drift)
    print(dtype, row["engine"], public, row["storage"], round(row["iteration_ms"], 3), flush=True)
    return row, g, torch.stack([a[1] for a in measured]), torch.stack([a[2] for a in measured])


def inverse(dtype, width, repeat, model="sin", *, preparation_dtype=None):
    rows = []
    ref_y, ref_grad = None, None
    for module, public, graph, checkpoint in (
        (reference, False, True, False),
        (integrated, False, True, False),
        (integrated, True, True, False),
        (integrated, False, False, True),
    ):
        row, g, y, grad = measure_inverse(
            dtype,
            width,
            repeat,
            module,
            model=model,
            public=public,
            graph=graph,
            checkpoint=checkpoint,
            preparation_dtype=preparation_dtype,
        )
        if not torch.isfinite(y).all() or not torch.isfinite(grad).all() or not grad[0].norm() > 0:
            raise RuntimeError("Expected finite fields and nonzero finite design gradients")
        row["design_gradient_l2"] = float(grad[0].norm())
        if ref_y is None:
            ref_y, ref_grad = y, grad
        row["relative_field_vs_B"] = relative(y, ref_y)
        row["relative_gradient_vs_B"] = relative(grad, ref_grad)
        if not max(row["relative_field_vs_B"], row["relative_gradient_vs_B"]) < (
            5e-4 if dtype == torch.float32 else 5e-10
        ):
            raise RuntimeError(f"Inverse trajectory mismatch {row}")
        rows.append(row)
    return dict(
        dtype=str(dtype),
        shape=g.shape,
        dx_um=g.dx,
        steps=g.steps,
        dt_fs=g.dt_s * 1e15,
        duration_fs=g.dt_s * g.steps * 1e15,
        pml=g.pml,
        pml_profile=g.pml_profile,
        model=model,
        preparation_dtype=str(preparation_dtype or dtype),
        design_shape=(18, 3 * width, 3 * width),
        design_seed=391,
        optimizer="Adam",
        learning_rate=0.025,
        wavelengths_um=g.wavelengths,
        source_z=g.source_z,
        monitor_z=g.monitor_z,
        rows=rows,
    )


def calibration(repeat):
    cp = prepare_cuda_kernels()
    nop = cp.RawKernel('extern "C" __global__ void nop() {}', "nop")
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    nop((1,), (1,), (), stream=stream)
    a = torch.zeros(64 * 1024**2, device="cuda", dtype=torch.float32)
    b = torch.empty_like(a)
    b.copy_(a)
    overhead, bandwidth = [], []
    for _ in range(repeat):
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(1000):
            nop((1,), (1,), (), stream=stream)
        overhead.append((perf_counter() - start) * 1000)
        torch.cuda.synchronize()
        t0, t1 = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        t0.record()
        b.copy_(a)
        t1.record()
        t1.synchronize()
        bandwidth.append(2 * a.nbytes / (t0.elapsed_time(t1) * 1e6))
    return dict(nop_enqueue_us=median(overhead), copy_read_write_GBs=median(bandwidth))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--inverse-width", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    part = parser.add_mutually_exclusive_group()
    part.add_argument("--forward-only", action="store_true")
    part.add_argument("--inverse-only", action="store_true")
    parser.add_argument("--inverse-model", choices=("general", "sin"), default="sin")
    parser.add_argument(
        "--compare-preparation",
        action="store_true",
        help="also measure FP32 L0 inverse steps with FP64 classical preparation",
    )
    args = parser.parse_args()
    if args.compare_preparation and (args.inverse_model != "general" or args.forward_only):
        parser.error("--compare-preparation needs an inverse run with --inverse-model general")
    if not torch.cuda.is_available() or min(args.width, args.inverse_width) < 6 or args.repeat < 3:
        parser.error("Use CUDA with widths >= 6 and at least 3 repeats")
    if reference.BLOCK != integrated.BLOCK:
        parser.error("Unset LH_BLOCK for matched launch geometry")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    cp = prepare_cuda_kernels()
    info = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cupy=cp.__version__,
        repeat=args.repeat,
        block=integrated.BLOCK,
        device_capability=torch.cuda.get_device_capability(),
        tf32=False,
        calibration=calibration(args.repeat),
        forward=[],
        inverse=[],
    )
    if not args.inverse_only:
        for dtype in (torch.float32, torch.float64):
            for film in (False, True):
                info["forward"].append(forward(dtype, args.width, args.repeat, film))
    if not args.forward_only:
        for dtype in (torch.float32, torch.float64):
            info["inverse"].append(inverse(dtype, args.inverse_width, args.repeat, args.inverse_model))
            if args.compare_preparation and dtype == torch.float32:
                info["inverse"].append(
                    inverse(
                        dtype, args.inverse_width, args.repeat, "general", preparation_dtype=torch.float64
                    )
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    # Isolate CuPy's on-disk kernel cache. The first constructor per source
    # and precision includes NVRTC. Later constructors can hit memory caches.
    with tempfile.TemporaryDirectory(prefix="splg-cuda-") as cache:
        os.environ["CUPY_CACHE_DIR"] = cache
        main()
