"""Plan of a D4 layered SiN lens design (design_lens_d4_dist.py) on one multi-GPU node: the quarter of the cell cut
into y strips (one per GPU), record placement and segments, GPU memory per rank, host memory, time per design
iteration. Configuration: 60 nm coarse grid, 3840 nm SiN stack + 600 nm SiO2 cladding (PLANES node planes), 130 fs
(STEPS), 51 wavelengths. Costs: per-cell bytes measured with design_lens_d4_dist on the RTX 3060 (B_CELL, B_FIX),
per-cell-step times of the fused kernels measured with bench_dist on one GPU (NS; production TiO2 configuration,
the same kernels), record and snapshot sizes from cuda_yee (_Record: 6 fields x 2 HALO planes per step; snapshot:
the full state).
usage: python plan_dist.py DIAM_UM [DIAM_UM ...] [--gpus 8] [--gpu h200|h100|pro6000] [--host-gib 2000] [--layers 16]"""
import argparse
import math

ap = argparse.ArgumentParser()
ap.add_argument("diam", type=float, nargs="+", help="lens diameters (um)")
ap.add_argument("--margin", type=float, default=2.0)
ap.add_argument("--gpus", type=int, default=8)
ap.add_argument("--gpu", default="h200", choices=("h200", "h100", "pro6000"))
ap.add_argument("--host-gib", type=float, default=2000.0, help="host memory of the node")
ap.add_argument("--layers", type=int, default=16)
ap.add_argument("--lams", type=int, default=51)
ap.add_argument("--prep-chunk", type=int, default=16, help="rows of the preprocessing chunk (design_lens_d4_dist)")
ap.add_argument("--prep-cols", type=int, default=512, help="columns of the preprocessing chunk")
a = ap.parse_args()

GPUS = {"h200": (141.0, 0.17, 0.62), "h100": (80.0, 0.17, 0.62), "pro6000": (96.0, 0.17, 0.69)}   # GiB, ns fwd, fwd+grad
GIB = 2 ** 30
PLANES, STEPS = 111, 1547
B_CELL = 490.0           # GPU bytes per coarse cell of a design iteration without latent and focal weights (record in
                         # host memory): slope of the measured peaks, 400-520 B (RTX 3060, 8 x 256 preprocessing chunks)
B_FIX = 0.8              # GiB per rank independent of the size (context, kernels, closure), measured intercept
NNET, ACT = 69, 10       # closure planes and kept 64-channel activations of one preprocessing chunk (measured ~10)
REC_COL = STEPS * 36 * 4                       # interface record bytes per lateral column
SNAP_COL = 25 * 4 * PLANES                     # full-state snapshot bytes per lateral column (segments > 1)
SEG_COST = 0.27                                # extra time of the re-simulation of the segmented record (measured: 25-28 %)
PREP_SHARE = 0.10                              # preprocessing + closure (and their recomputation) per iteration, measured
gib, ns_fwd, ns_grad = GPUS[a.gpu]
print(f"{a.gpus} x {a.gpu} ({gib:.0f} GiB), host {a.host_gib:.0f} GiB; {PLANES} planes, {STEPS} steps, {a.layers} layers, "
      f"{a.lams} wavelengths")
for D in a.diam:
    N = int(math.ceil((D + 2 * a.margin) * 1000 / 120)) * 2
    Nq = N // 2
    cols = (Nq + 1) ** 2 / a.gpus                                         # lateral columns per rank
    cells = cols * PLANES
    lat = cols * 9 * a.layers * 4 * 5 / GIB                               # latent, its gradient, Adam, transpose buffer
    wq = cols * a.lams * 8 / GIB                                          # focal weights (complex64)
    prep = (a.prep_chunk + 20) * (min(a.prep_cols, Nq + 1) + 20) * NNET * 64 * 4 * ACT / GIB      # chunk transient
    base = B_FIX + cells * B_CELL / GIB + lat + wq + prep
    rec_full = cols * REC_COL / GIB
    snap = cols * SNAP_COL / GIB
    best = None
    for seg in (1, 2, 3, 4, 5, 6, 8, 12, 16):
        rec = rec_full / seg
        snaps = snap * (seg if seg > 1 else 0)
        for where, g_, h_ in (("device", base + rec + snaps, 0.0), ("cpu", base, a.gpus * (rec + snaps))):
            if g_ < 0.92 * gib and h_ < 0.85 * a.host_gib:
                t = cells * STEPS * ns_grad * 1e-9 * (1 + (SEG_COST if seg > 1 else 0)) * (1 + PREP_SHARE) \
                    + cells * STEPS * ns_fwd * 1e-9 / 10                  # binary evaluation every 10 iterations
                cand = (t, seg, where, g_, h_)
                if best is None or cand < best:
                    best = cand
    head = (f"D = {D:g} um: quarter {Nq + 1}^2 x {PLANES} = {(Nq + 1) ** 2 * PLANES:.3g} cells, {cols * PLANES:.3g} per GPU; "
            f"record {rec_full * a.gpus:.0f} GiB in total unsegmented, snapshot {snap * a.gpus:.0f} GiB")
    if best is None:
        print(head + "\n   does not fit this node")
        continue
    t, seg, where, g_, h_ = best
    print(head + f"\n   --segments {seg} --trace {where} --prep-chunk {a.prep_chunk} --prep-cols {a.prep_cols}: {g_:.0f} GiB "
          f"per GPU, {h_:.0f} GiB host, ~{t:.0f} s per iteration, ~{t * 350 / 3600:.1f} h for 350 iterations")
