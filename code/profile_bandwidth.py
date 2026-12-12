"""Optional CUPTI 12.8 user ranges for the matched forward loops.

Run in a separate process from the timing benchmark. Use --library to select
the 64-bit cupti DLL or SO in the CUDA toolkit. Performance-counter permission
and a GPU with range profiling are required. No settings are changed.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes as c
import json
import os
from pathlib import Path
from statistics import median

import torch

import benchmark_engines as bench

METRICS = (b"dram__bytes_read.sum", b"dram__bytes_write.sum", b"gpu__time_duration.sum")


class CUPTI:
    """Small binding to the profiler target, host and range C APIs, CUDA 12.8."""

    def __init__(self, library, stack):
        if os.name == "nt":
            stack.enter_context(os.add_dll_directory(str(library.parent)))
            driver = c.WinDLL("nvcuda.dll")
            self.lib = c.WinDLL(str(library))
        else:
            driver = c.CDLL("libcuda.so.1")
            self.lib = c.CDLL(str(library))
        context = c.c_void_p()
        if driver.cuCtxGetCurrent(c.byref(context)) or not context.value:
            raise RuntimeError("Create the CUDA context first")
        self.call("ProfilerInitialize")
        stack.callback(self.call, "ProfilerDeInitialize")
        chip = self.call("DeviceGetChipName", "device:n name:s", torch.cuda.current_device())
        self.name = chip.name.decode()
        query = "ctx:p size:n image:p"
        available = self.call("ProfilerGetCounterAvailability", query, context)
        self.available = c.create_string_buffer(available.size)
        self.call("ProfilerGetCounterAvailability", query, context, available.size, self.available)
        self.host = self.call(
            "ProfilerHostInitialize", "kind:i name:s available:p host:p", 0, chip.name, self.available
        ).host
        stack.callback(self.call, "ProfilerHostDeinitialize", "host:p", self.host)
        self.names = (c.c_char_p * len(METRICS))(*METRICS)
        self.call(
            "ProfilerHostConfigAddMetrics", "host:p names:p count:n", self.host, self.names, len(METRICS)
        )
        size = self.call("ProfilerHostGetConfigImageSize", "host:p size:n", self.host).size
        self.config = c.create_string_buffer(size)
        self.call("ProfilerHostGetConfigImage", "host:p size:n config:p", self.host, size, self.config)
        self.obj = self.call("RangeProfilerEnable", "ctx:p obj:p", context).obj
        stack.callback(self.call, "RangeProfilerDisable", "obj:p", self.obj)

    def call(self, name, spec="", *values):
        # CUPTI_PROFILER_STRUCT_SIZE ends at the last field, excluding tail padding.
        typ = dict(n=c.c_size_t, p=c.c_void_p, i=c.c_uint32, h=c.c_uint16, b=c.c_uint8, s=c.c_char_p)
        fields = [("structSize", c.c_size_t), ("pPriv", c.c_void_p)]
        for field in spec.split():
            key, kind = field.split(":")
            fields.append((key, typ[kind]))

        class Params(c.Structure):
            _fields_ = fields

        key, last = fields[-1]
        size = getattr(Params, key).offset + c.sizeof(last)
        args = Params(size, None)
        for value, (key, kind) in zip(values, fields[2:]):
            if kind == c.c_void_p and not isinstance(value, int):
                value = c.cast(value, c.c_void_p)
            setattr(args, key, value)
        result = getattr(self.lib, "cupti" + name)(c.byref(args))
        if result:
            message = c.c_char_p()
            self.lib.cuptiGetResultString(result, c.byref(message))
            raise RuntimeError(f"{name} failed with {result} {message.value!r}")
        return args

    def measure(self, run, reset):
        def target(name, spec="", *values):
            return self.call("RangeProfiler" + name, "obj:p " + spec, self.obj, *values)

        size = target(
            "GetCounterDataSize", "names:p count:n ranges:n nodes:i size:n", self.names, len(METRICS), 1, 1
        ).size
        counter = c.create_string_buffer(size)
        target("CounterDataImageInitialize", "size:n data:p", size, counter)
        # CUPTI_UserRange, CUPTI_UserReplay, one named range and one level.
        target(
            "SetConfig",
            "configSize:n config:p size:n data:p ranges:i replay:i maxRanges:n levels:h minLevel:h passIndex:n target:h",
            len(self.config),
            self.config,
            size,
            counter,
            2,
            3,
            1,
            1,
            1,
            0,
            1,
        )
        for _ in range(16):
            reset()
            torch.cuda.synchronize()
            target("Start")
            try:
                target("PushRange", "name:s", b"propagation")
                try:
                    run()
                    torch.cuda.synchronize()
                finally:
                    target("PopRange")
            finally:
                state = target("Stop", "passIndex:n level:n submitted:b")
            if state.submitted:
                break
        else:
            raise RuntimeError("CUPTI requested too many passes")
        if target("DecodeData", "dropped:n").dropped:
            raise RuntimeError("CUPTI dropped a range")
        info = self.call("RangeProfilerGetCounterDataInfo", "image:p size:n ranges:n", counter, size)
        if info.ranges != 1:
            raise RuntimeError(f"Expected one CUPTI range, got {info.ranges}")
        values = (c.c_double * len(METRICS))()
        self.call(
            "ProfilerHostEvaluateToGpuValues",
            "host:p image:p size:n index:n names:p count:n values:p",
            self.host,
            counter,
            size,
            0,
            self.names,
            len(METRICS),
            values,
        )
        reads, writes, duration_ns = values
        if not min(reads, writes, duration_ns) > 0:
            raise RuntimeError("No usable traffic or duration counters")
        return dict(
            read_bytes=reads, write_bytes=writes, duration_ns=duration_ns, GB_s=(reads + writes) / duration_ns
        )


@torch.no_grad()
def measure(profiler, dtype, width, repeat):
    g = bench.HodgeGrid((width, width, 96), bench.DX, 144, 29, 47, bench.LAM)
    sim = bench.HodgeSimulation(g, bench.pulse(g, dtype), engine="cuda")
    rows = []
    for name, module, corrected in (
        ("A", None, False),
        ("B", bench.reference, False),
        ("C", bench.integrated, False),
        ("B", bench.reference, True),
        ("C", bench.integrated, True),
    ):
        acc = sim.wave.new_zeros((1, len(bench.LAM), 2, 2, width, width))
        if module is None:
            advance, reset, _ = bench.native_step(sim, acc)
        else:
            advance, reset, _ = bench.nonlocal_step(sim, acc, module, corrected)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            reset()
            advance(g.monitor_z)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            advance(g.monitor_z)
        reset()
        graph.replay()
        torch.cuda.synchronize()
        samples = [profiler.measure(graph.replay, reset) for _ in range(repeat)]
        rows.append(
            dict(
                engine=name,
                operator="Hodge" if corrected else "Yee",
                median_GB_s=median(s["GB_s"] for s in samples),
                samples=samples,
            )
        )
        del graph, advance, reset
    return dict(dtype=str(dtype), shape=g.shape, steps=g.steps, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--repeat", type=int, default=7)
    args = parser.parse_args()
    if args.width < 6 or args.repeat < 3:
        parser.error("Use width >= 6 and at least 3 repeats")
    bench.prepare_cuda_kernels()
    torch.cuda.current_stream()
    with ExitStack() as stack:
        profiler = CUPTI(args.library.resolve(strict=True), stack)
        info = dict(
            gpu=torch.cuda.get_device_name(),
            chip=profiler.name,
            metrics=[v.decode() for v in METRICS],
            results=[measure(profiler, t, args.width, args.repeat) for t in (torch.float32, torch.float64)],
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
