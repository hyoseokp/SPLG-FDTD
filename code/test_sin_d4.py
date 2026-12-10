"""D4 images of the coarse solver inputs (train_sin.d4_volume / d4_inputs): the classical model of the image of a random
SiN stack under every element of D4 must equal the image of the classical model (the subpixel-smoothing kernel is equivariant),
and g^-1 g must be the identity. usage: python test_sin_d4.py"""
import os

os.environ.setdefault("LH_LAMBDAS_NM", "420,540,670")
import torch  # noqa: E402

import train_sin as ts  # noqa: E402
import sin  # noqa: E402

dev = "cuda"
P = ts.cm.grid_spec(60)["nz"] + 1
eps_inf, _, _ = sin.fit_poles(60, 0.42)
rho = torch.stack([sin.random_sin(s)[0] for s in (1, 2)]).to(dev)
T, W = sin.coarse_classical_fast(rho, eps_inf, P)
scale = T.abs().max()
worst = 0.0
for g in ts.D4[1:]:
    Tg, Wg = sin.coarse_classical_fast(ts.d4_volume(rho, g), eps_inf, P)
    Ti, Wi = ts.d4_inputs(T, list(W), g)
    e = max(float((Tg - Ti).abs().max() / scale), *[float((x - y).abs().max()) for x, y in zip(Wg, Wi)])
    Tb, Wb = ts.d4_inputs(Ti, Wi, g, inverse=True)
    r = max(float((Tb - T).abs().max()), *[float((x - y).abs().max()) for x, y in zip(Wb, W)])
    rv = float((ts.d4_volume(ts.d4_volume(rho, g), g, inverse=True) - rho).abs().max())
    print(f"g {g}: classical(g rho) vs g classical(rho) {e:.1e}, g^-1 g inputs {r:.1e}, volume {rv:.1e}")
    worst = max(worst, e, r, rv)
print("PASS" if worst < 1e-5 else "FAIL", f"worst {worst:.1e}")
