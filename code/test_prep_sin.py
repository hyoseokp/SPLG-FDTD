"""Validation of the fused preprocessing kernels on the SiN layout, double precision: the classical octant tensors and pole weights of a random
continuous SiN stack in silica (sin.coarse_classical_fast against a torch reference on the voxels), the Cholesky closure corrections
(prep_cuda.corrected against train3d.corrected), and the first closure layer as a strided convolution against explicit windows.
usage: python test_prep_sin.py"""
import json
import os
from pathlib import Path

os.environ.setdefault("LH_PERIOD_NM", "2400")
import sin  # noqa: E402
sin.install(3840)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import common as cm  # noqa: E402
import prep_cuda  # noqa: E402
import tio2  # noqa: E402
import train3d as t3  # noqa: E402
import train_sin as ts  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev, dt = "cuda", torch.float64
torch.manual_seed(0)
P = yt.Grid(60, 0.42).nz + 1
eps_inf = 2.0
rel = lambda a, b: float((a - b).abs().max() / b.abs().max())


def classical_vox(rho, eps_inf_sin, P, sigma=0.5):
    """Reference of sin.coarse_classical_fast: octant means on the voxels, subpixel-smoothed tensor and slope, silica gap fill and cladding, air above."""
    eps_ref, bg = sin.eps_ref(), cm.EPS_SIO2
    B_, Z, n, _ = rho.shape
    NS, N = Z // 3, n // 3
    spec = cm.grid_spec(60)
    k0, kair = spec["k_slab"][0], spec["k_air"]
    e = bg + rho * (eps_ref - bg)
    sm = tio2._smoothed(rho, sigma)
    gx = 0.5 * (torch.roll(sm, -1, -1) - torch.roll(sm, 1, -1))
    gy = 0.5 * (torch.roll(sm, -1, -2) - torch.roll(sm, 1, -2))
    sz = torch.cat([sm[:, :1], sm, sm[:, -1:]], 1)
    gz = 0.5 * (sz[:, 2:] - sz[:, :-2])
    fields = (e, 1 / e, rho, rho / e ** 2, gx, gy, gz)
    def zpm(a):
        return (2 * a[:, 0::3] + a[:, 1::3]) / 3, (2 * a[:, 2::3] + a[:, 1::3]) / 3
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    Tn = torch.zeros(B_, P, 8, 6, N, N, device=rho.device, dtype=rho.dtype)
    Bn = torch.zeros(B_, P, 8, 6, N, N, device=rho.device, dtype=rho.dtype)
    for p in range(P):
        for o in range(8):
            bz = (o >> 2) & 1
            air = p >= kair if bz == 0 else p > kair
            Tn[:, p, o, :3] = 1.0 if air else 1 / bg
    for o in range(8):
        bx, by, bz = o & 1, (o >> 1) & 1, (o >> 2) & 1
        vals = []
        for a in fields:
            ax = tio2._plus_minus(a, -1)[bx]
            ay = tio2._plus_minus(ax, -2)[by]
            vals.append(zpm(ay)[bz])
        ea, ia, fa, qa, nx, ny, nz = vals
        nn = (nx * nx + ny * ny + nz * nz).clamp_min(1e-24).sqrt()
        ok = nn > 1e-12
        nv = [torch.where(ok, v / nn, torch.zeros_like(v)) for v in (nx, ny, nz)]
        H_, beta, dE = 1.0 / ia, qa / ia ** 2, eps_inf_sin - eps_ref
        E6, B6 = [], []
        for a_, b_ in pairs:
            P_ = nv[a_] * nv[b_]
            I_ = 1.0 if a_ == b_ else 0.0
            Bt = fa * (I_ - P_) + beta * P_
            E6.append(ea * (I_ - P_) + H_ * P_ + Bt * dE)
            B6.append(Bt)
        E6, B6 = torch.stack(E6, -1), torch.stack(B6, -1)
        xx, yy, zz, xy, xz, yz = E6.unbind(-1)
        M_ = torch.stack([torch.stack([xx, xy, xz], -1), torch.stack([xy, yy, yz], -1), torch.stack([xz, yz, zz], -1)], -2)
        Ki = torch.linalg.inv(M_)
        K6 = torch.stack([Ki[..., 0, 0], Ki[..., 1, 1], Ki[..., 2, 2], Ki[..., 0, 1], Ki[..., 0, 2], Ki[..., 1, 2]], 2)
        planes = slice(k0, k0 + NS) if bz == 0 else slice(k0 + 1, k0 + NS + 1)
        Tn[:, planes, o] = K6
        Bn[:, planes, o] = B6.permute(0, 1, 4, 2, 3)
    W = yt.oct_diagonals(torch.cat([Bn[:, :, :, :3], torch.zeros_like(Bn[:, :, :, :3])], 3))
    return Tn, W


fast = lambda r, e_, P_: sin.coarse_classical_fast(r, e_, P_)
rho = torch.rand(1, 192, 120, 120, device=dev, dtype=dt)
rho = tio2._smoothed(rho, 1.5).clamp(0, 1)
outs, grads = [], []
for f in (classical_vox, fast):
    r = rho.clone().requires_grad_(True)
    T, W = f(r, eps_inf, P)
    outs.append((T, W))
    gen = torch.Generator(device=dev).manual_seed(1)
    loss = (T * torch.randn(T.shape, device=dev, dtype=dt, generator=gen)).sum()
    loss = loss + sum((w * torch.randn(w.shape, device=dev, dtype=dt, generator=gen)).sum() for w in W)
    loss.backward()
    grads.append(r.grad)
(Tr, Wr), (Tf, Wf) = outs
res = dict(kottke_T=rel(Tf, Tr), kottke_W=max(rel(a, b) for a, b in zip(Wf, Wr)), kottke_grad=rel(grads[1], grads[0]))
print(res, flush=True)

Ts = Tr[:, 17:83].detach()
d = 0.3 * torch.randn(Ts.shape, device=dev, dtype=dt)
d[:, :, :, 3:] *= 3
outs, grads = [], []
for f in (lambda T_, d_: t3.corrected(T_.permute(0, 1, 2, 4, 5, 3), d_.permute(0, 1, 2, 4, 5, 3)).permute(0, 1, 2, 5, 3, 4), prep_cuda.corrected):
    T_, d_ = Ts.clone().requires_grad_(True), d.clone().requires_grad_(True)
    out = f(T_, d_)
    outs.append(out)
    gen = torch.Generator(device=dev).manual_seed(2)
    (out * torch.randn(out.shape, device=dev, dtype=dt, generator=gen)).sum().backward()
    grads.append((T_.grad, d_.grad))
res.update(closure_out=rel(outs[1], outs[0]), closure_grad_T=rel(grads[1][0], grads[0][0]), closure_grad_d=rel(grads[1][1], grads[0][1]))
print(res, flush=True)

net = ts.ClosureSiN(64, 4).to(dev).double()
torch.nn.init.normal_(net.head.weight, std=0.05)
rb = (torch.rand(1, 192, 120, 120, device=dev, dtype=dt) > 0.5).to(dt).requires_grad_(True)
Tb, _ = sin.coarse_classical_fast(rb.detach(), eps_inf, P)
dT1, dW1 = net(rb, Tb)
g1 = torch.autograd.grad((dT1 ** 2).sum() + (dW1 ** 2).sum(), rb)[0]
B_, N_ = 1, Tb.shape[-1]
vol = sin.node_window_volume(rb, ts.NET0, ts.NNET)
win = vol.unfold(2, 4, 3).unfold(3, 4, 3).unfold(4, 4, 3)
win = win.reshape(B_, 1, ts.NNET, N_, N_, 64)[:, 0].permute(0, 4, 1, 2, 3)
x = torch.cat([win, Tb[:, ts.NET0:ts.NET0 + ts.NNET].permute(0, 2, 3, 1, 4, 5).reshape(B_, 48, ts.NNET, N_, N_)], 1)
h = F.gelu(net.inp(x))
for conv in net.body:
    h = ts._body_layer(conv, h)
dd = net.head(h)[:, :, ts.OUT0 - ts.NET0:ts.OUT0 - ts.NET0 + ts.NOUT]
dT0 = dd[:, :48].reshape(B_, 8, 6, ts.NOUT, N_, N_).permute(0, 3, 1, 2, 4, 5)
g0 = torch.autograd.grad((dT0 ** 2).sum() + (dd[:, 48:] ** 2).sum(), rb)[0]
res.update(stride_out=rel(dT1, dT0), stride_grad=rel(g1, g0))
print(res, flush=True)
json.dump(res, open(Path(__file__).resolve().parents[1] / "paper" / "figdata" / "prep_sin.json", "w"), indent=1)
