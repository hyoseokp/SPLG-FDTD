"""Validation of the fused preprocessing kernels (prep_cuda) against the torch reference, double precision: the
classical octant tensors and pole weights of a random continuous TiO2 volume (tio2.coarse_classical_fast vs
coarse_classical_vox) and the Cholesky closure corrections (prep_cuda.corrected vs train3d.corrected), forward
values and gradients of a random linear functional."""
import os

os.environ.setdefault("LH_PERIOD_NM", "2400")
import tio2  # noqa: E402
tio2.install(1200, 60.0)
import torch  # noqa: E402

import prep_cuda  # noqa: E402
import train3d as t3  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev, dt = "cuda", torch.float64
torch.manual_seed(0)
P = yt.Grid(60, 0.42).nz + 1
eps_inf = 2.0
rel = lambda a, b: float((a - b).abs().max() / b.abs().max())

# ---- classical model
rho = torch.rand(2, 60, 120, 120, device=dev, dtype=dt)
rho = tio2._smoothed(rho, 1.5).clamp(0, 1)                     # continuous, with interfaces of all orientations
outs, grads = [], []
for f in (tio2.coarse_classical_vox, tio2.coarse_classical_fast):
    r = rho.clone().requires_grad_(True)
    T, W = f(r, 1200, eps_inf, P)
    outs.append((T, W))
    gen = torch.Generator(device=dev).manual_seed(1)
    loss = (T * torch.randn(T.shape, device=dev, dtype=dt, generator=gen)).sum()
    loss = loss + sum((w * torch.randn(w.shape, device=dev, dtype=dt, generator=gen)).sum() for w in W)
    loss.backward()
    grads.append(r.grad)
(Tr, Wr), (Tf, Wf) = outs
print("classical  T  :", rel(Tf, Tr), " W:", [rel(a, b) for a, b in zip(Wf, Wr)])
print("classical  d/drho:", rel(grads[1], grads[0]), " grad norm", float(grads[0].norm()))

# ---- closure corrections
Ts = Tr[:, 15:40].detach()                                        # (B, planes, 8, 6, N, N), SPD
d = 0.3 * torch.randn(Ts.shape, device=dev, dtype=dt)
d[:, :, :, 3:] *= 3
outs, grads = [], []
for k, f in enumerate((lambda T_, d_: t3.corrected(T_.permute(0, 1, 2, 4, 5, 3), d_.permute(0, 1, 2, 4, 5, 3)).permute(0, 1, 2, 5, 3, 4),
                       prep_cuda.corrected)):
    T_, d_ = Ts.clone().requires_grad_(True), d.clone().requires_grad_(True)
    out = f(T_, d_)
    outs.append(out)
    gen = torch.Generator(device=dev).manual_seed(2)
    (out * torch.randn(out.shape, device=dev, dtype=dt, generator=gen)).sum().backward()
    grads.append((T_.grad, d_.grad))
print("corrected  out:", rel(outs[1], outs[0]))
print("corrected  dT :", rel(grads[1][0], grads[0][0]), " dd:", rel(grads[1][1], grads[0][1]))
lam = t3.lam_max3(t3._mat(outs[0].permute(0, 1, 2, 4, 5, 3)))
print("share of octants with lambda_max scaling active:", float((lam > 1 - 1e-9).double().mean()))

# ---- closure network: first layer as a strided convolution vs the explicit windows (same weights)
import torch.nn.functional as F  # noqa: E402

import train_tio2 as tt  # noqa: E402
net = tt.ClosureTiO2(64, 4).to(dev).double()
torch.nn.init.normal_(net.head.weight, std=0.05)
rb = (torch.rand(1, 60, 120, 120, device=dev, dtype=dt) > 0.5).to(dt).requires_grad_(True)
Tb, _ = tio2.coarse_classical_fast(rb.detach(), 1200, eps_inf, P)
dT1, dW1 = net(rb, Tb)
g1 = torch.autograd.grad((dT1 ** 2).sum() + (dW1 ** 2).sum(), rb)[0]
B_, N_ = 1, Tb.shape[-1]
x = torch.cat([tio2.node_windows_vox(rb, tt.NET0, tt.NNET),
               Tb[:, tt.NET0:tt.NET0 + tt.NNET].permute(0, 2, 3, 1, 4, 5).reshape(B_, 48, tt.NNET, N_, N_)], 1)
h = F.gelu(net.inp(x))
for conv in net.body:
    h = tt._body_layer(conv, h)
d = net.head(h)[:, :, tt.OUT0 - tt.NET0:tt.OUT0 - tt.NET0 + tt.NOUT]
dT0 = d[:, :48].reshape(B_, 8, 6, tt.NOUT, N_, N_).permute(0, 3, 1, 2, 4, 5)
g0 = torch.autograd.grad((dT0 ** 2).sum() + (d[:, 48:] ** 2).sum(), rb)[0]
print("closure first layer as convolution: out", rel(dT1, dT0), " d/drho", rel(g1, g0))
