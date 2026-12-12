"""Stability of the lossless scheme for arbitrary network outputs: octant tensors corrected by random outputs of growing size, and white-noise
tensors, in random structures of index up to 3.6 that fill the whole domain. (1) largest eigenvalue of dt^2 N0 C K C^T / 4 against the
bound; (2) extreme eigenvalues of K; (3) largest field norm in windows of 20,000 steps after the source, periodic and Bloch faces,
conducting end planes. Fails if a norm grows. The absorbing layers are outside the proof: pml_modes.py gives their growth rates."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import solver as sv
import prep_cuda
import yee3d_torch as yt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=sv.CODE.parent / "runs_local" / "general" / "stability.json")
args = parser.parse_args()
dev, WINDOW, WINDOWS = "cuda", 20000, 3
fit = json.load(open(Path(__file__).with_name("k0n0_60_0.42.json")))
sv.install(H_nm=360, T_fs=20.0, period_nm=1200, lam=np.linspace(600, 1600, 5))
s = sv.Solver(60, stencils=fit)
P, n = s.g.nz + 1, s.n
# Keep the independent power-iteration diagnostic for either field backend.
sim = yt.Simulation(yt.Grid(60, fit["dt"]), dev)
k0, n0 = torch.tensor(fit["k0"], device=dev), torch.tensor(fit["n0"], device=dev)
g = torch.Generator(dev).manual_seed(0)


def extreme_K(T, sign, iters=300):
    """Extreme eigenvalue of K by power iteration on K (sign 1) or top - K (sign -1)."""
    kd, top = yt.k_diagonals(T), 3.0
    v = [torch.randn(1, p, n, n, device=dev, generator=g, dtype=torch.float64) for p in (P, P, P - 1)]
    for _ in range(iters):
        w = yt.apply_K(*v, T, kd, None, k0)
        w = w if sign > 0 else [top * a - b for a, b in zip(v, w)]
        nn = math.sqrt(sum(float((a ** 2).sum()) for a in w))
        v = [a / nn for a in w]
    return nn if sign > 0 else top - nn


def norms(T, theta):
    q = sv.Solver(60, stencils=fit)
    q.ae.zero_(), q.ah.zero_()                                              # no absorbing layers
    q.set_bloch(None if theta is None else np.array(theta))
    Sx, Sy, Sz, _, OD = sv.cu.plane_inputs(T)
    S, OD = [q._pair(v).contiguous() for v in (Sx, Sy, Sz)], q._pair(OD).contiguous()
    B = S[0].shape[0]
    st, buf = q.new_state(B), q.buffers(B)
    acc = torch.zeros((B, q.dft.shape[1], 2, 2, q.ny, q.nx), device=dev)
    prof = torch.randn(B, 2, q.ny, q.nx, device=dev, generator=g)
    for m in range(q.g.steps):
        q.gstep(st, m, S, OD, prof, acc, buf)
    q.wave, out = np.zeros(1), []
    for _ in range(WINDOWS):
        top = 0.0
        for m in range(WINDOW):
            q.gstep(st, 0, S, OD, prof, acc, buf)
            if m % 100 == 0:
                top = max(top, math.sqrt(sum(float((st[k].double() ** 2).sum()) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"))))
        out.append(top)
    return out


rows = []
for amp in (0.0, 0.3, 1.0, 3.0, "white"):
    e = 1 + (3.6 ** 2 - 1) * (torch.rand(1, 3 * (P - 1), 3 * n, 3 * n, device=dev, generator=g) > 0.5)
    T = sv.classical(e.float(), P)
    if amp == "white":
        T = torch.zeros_like(T)
        T[:, :, :, :3] = 1.0                                                # vacuum tensors, random factors, capped at 1
        T = prep_cuda.corrected(T, (2 * torch.randn(T.shape, dtype=T.dtype, device=dev, generator=g)).contiguous())
    elif amp:
        T = prep_cuda.corrected(T, (amp * torch.randn(T.shape, device=dev, generator=g)).contiguous())
    r = dict(amplitude=amp, certificate=sim.lambda_max(T, yt.k_diagonals(T), None, k0.float(), n0.float(), iters=300) * fit["dt"] ** 2 / 4,
             K_max=extreme_K(T.double(), 1), K_min=extreme_K(T.double(), -1), periodic=norms(T, None), bloch=norms(T, [[1.1, -0.6]]))
    rows.append(r)
    print(r, flush=True)
    assert r["certificate"] < fit["bound"] and r["K_min"] > 0
    for k in ("periodic", "bloch"):
        assert max(r[k]) < 1.1 * r[k][0], (amp, k, "the field grows")
args.output.parent.mkdir(parents=True, exist_ok=True)
results = dict(seed=0, engine=sv.ENGINE, shape=[n, n, P - 1], bound=fit["bound"], window=WINDOW, rows=rows)
args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
print("passed")
