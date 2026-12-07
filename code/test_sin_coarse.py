"""Coarse SiN solver (train_sin.Coarse: k0n0_coarse_sin.json stencils, two poles with M, classical tensors) on the
3840 nm stack: finite exit orders for random stacks and a solid SiN block, and no late-time growth (the exit orders of a
long run stay bounded; the explicit poles with M are stable at the fitted dt). usage: python test_sin_coarse.py"""
import os
import sys

os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
T_LONG = 400
os.environ["LH_SIN_T_FS"] = str(T_LONG)
import torch  # noqa: E402

import train_sin as ts  # noqa: E402
import sin  # noqa: E402

dev = "cuda"
co = ts.Coarse(dev)
print(f"dt {co.fit['dt']}, steps {co.grid.steps} ({T_LONG} fs), poles eps_inf {co.eps_inf:.3f} max |dn| {co.pole_err:.1e}")
rho = torch.stack([sin.random_sin(s)[0] for s in (0, 1)] + [torch.ones(sin.H_NM // 20, 120, 120)]).to(dev)
with torch.no_grad():
    T, W = co.classical(rho)
    o = co.orders(T, list(W))
ok = bool(torch.isfinite(o).all())
nrm = o.abs().pow(2).sum((-1, -2, -3)).sqrt()                    # (B, F)
print("finite", ok, "| ||orders|| per sample (max over lambda):", nrm.max(1).values.cpu().numpy().round(3))
print("PASS" if ok and float(nrm.max()) < 3 else "FAIL")
sys.exit(0 if ok else 1)
