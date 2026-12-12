"""Checks: (1) the general run equals cuda_yee.run for a uniform source; (2) gradient with profile, octant couplings and
lateral absorber against finite differences (fp64); (3) the 48 frames leave the classical model invariant and invert;
(4) zero correction in homogeneous media, zero-init = classical; (5) stencil error over the index range;
(6) oblique source in silica, coarse against fine; (7) time per run."""
import json, time
import numpy as np, torch
import solver as sv, closure as cl, structures as ss
import common as cm, prep_cuda
from engine import cu
dev = "cuda"
sv.install(H_nm=360, T_fs=12.0, period_nm=600, lam=np.array([500., 700, 1000]))
g = torch.Generator().manual_seed(0)
eps = (1 + 5 * torch.rand(2, 3 * 42, 30, 30, generator=g)).to(dev)
s = sv.Solver(60, dtype=torch.float64)
P = s.g.nz + 1
assert eps.shape[1] == 3 * (P - 1), (eps.shape, P)
T = sv.classical(eps.double(), P)
one = torch.zeros(2, 2, 10, 10, device=dev); one[:, 0] = 1
a, b = s.run(T, one), cu.run(s, T)
print("(1) against cuda_yee.run:", float((a - b).abs().max() / b.abs().max()))
for sp in (0, 180):
    s = sv.Solver(60, sponge_nm=sp, dtype=torch.float64)
    pr = torch.stack([s.profile([(1, 0, .3, 1., .4), (0, 0, 0, .2, 1.)]), s.profile([(1, -1, 0., .5, 1.)])])
    T1 = T.clone().requires_grad_(True)
    G = torch.randn(2, 3, 2, 10, 10, dtype=torch.complex128, device=dev, generator=torch.Generator(dev).manual_seed(1))
    J = lambda t: (s.run(t, pr) * G.conj()).real.sum()
    J(T1).backward()
    d = torch.randn(T.shape, dtype=torch.float64, device=dev, generator=torch.Generator(dev).manual_seed(2)) * T[:, :, :, :1]
    h = 1e-5
    with torch.no_grad():
        fd = float(J(T + h * d) - J(T - h * d)) / (2 * h)
    print(f"(2) sponge {sp}: adjoint / finite difference - 1 = {float((T1.grad * d).sum()) / fd - 1:.1e}")
cube = eps[:1, :30].double()
def cubic_T(e):  # classical tensors of the interior nodes (z is not periodic)
    return sv.classical(e, 11)[:, 2:9][..., 2:9, 2:9]
T0, worst, inv = cubic_T(cube), 0, 0
for fr in cl.FRAMES:
    # interior nodes 2..8 of the cube are mapped onto themselves by flips (node i -> 10 - i)
    worst = max(worst, float((cubic_T(cl.turn_vox(cube, fr).contiguous()) - cl.turn_T(T0, fr)).abs().max()))
    inv = max(inv, float((cl.turn_T(cl.turn_T(T0, fr), fr, True) - T0).abs().max()))
print(f"(3) classical model under the 48 frames: {worst:.1e}, inverse {inv:.1e}")
pad = torch.full_like(cube, 2.0); pad[:, 9:21, 9:21, 9:21] = cube[:, 9:21, 9:21, 9:21]   # same, away from the z ends
T0 = cubic_T(pad)
print("    with a homogeneous margin:", max(float((cubic_T(cl.turn_vox(pad, fr).contiguous()) - cl.turn_T(T0, fr)).abs().max()) for fr in cl.FRAMES))
net = cl.Closure().to(dev).double()
print("(4) zero init - classical:", float((net(eps.double(), T) - T).abs().max()), end="; ")
torch.nn.init.normal_(net.head.weight, 0, .02)
e = torch.full_like(eps[:1], 6.25).double(); Th = sv.classical(e, P)
print("homogeneous:", float((net(e, Th) - Th).abs().max()), " heterogeneous:", float((net(eps.double(), T) - T).abs().max()))
fr = cl.FRAMES[29]
print("    frame changes an untrained net by", float((net(eps.double(), T, fr) - net(eps.double(), T)).abs().max()), "shape ok")
import stencil_error as se
se.main()
sv.install(); dev = "cuda"
S = {dx: sv.Solver(dx) for dx in (60, 20)}
k0 = torch.full((168, 90, 90), cm.EPS_SIO2)
lam = np.array(cm.LAMBDAS_NM)
for w in ((1, 0, 0., 1., 0.), (1, 0, 0., 0., 1.), (2, 1, 0., 1., 0.)):
    o = {}
    for dx in (60, 20):
        p = S[dx].profile([w])[None]
        E = S[60].run(sv.classical(k0[None].to(dev), 57), p) if dx == 60 else S[20].run_reference(k0, p)
        o[dx] = S[dx].orders(E)[0]
    ok = lam * np.hypot(w[0], w[1]) / 1800 < 0.9 * 1.444
    r = (o[60] - o[20]).abs().pow(2).sum((-1, -2, -3)).sqrt() / o[20].abs().pow(2).sum((-1, -2, -3)).sqrt()
    print(f"(6) order {w[:2]} pol {w[3:]}: silica, 60 against 20 nm, mean {float(r[torch.tensor(ok)].mean()):.4f} max {float(r[torch.tensor(ok)].max()):.4f}")
eps, waves, meta = ss.device(3)
print(meta["family"], meta["n_lo"], meta["n_hi"], eps.shape)
for dx in (60, 20, 10):
    s = sv.Solver(dx); p = s.profile(waves)[None]
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        E = s.run(sv.classical(eps[None].to(dev), 57), p) if dx == 60 else s.run_reference(eps, p)
    torch.cuda.synchronize(); t = time.time() - t
    o[dx] = s.orders(E)
    print(f"(7) {dx} nm: {t:.1f} s, {s.g.steps} steps, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
t = (4 * o[10] - o[20]) / 3
for dx in (60, 20, 10):
    e, m = sv.rel_error(o[dx], t, [meta["n_hi"]])
    print(f"    {dx} nm error against Richardson {float(e[m].mean()):.4f} over {int(m.sum())} wavelengths")
