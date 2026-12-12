"""Validation of the symmetry-reduced (quarter-cell, mirror ghost) solver d4_yee against the full periodic cell:
random quarter inputs (production physics of the coarse TiO2 solver: K0 / N0 stencils, octant couplings, two poles
with M, active planes, reverse reconstruction) are mirror-extended to an exactly symmetric full cell; the exit field
of the quarter run (unfolded) and the gradients with respect to the quarter inputs (through a symmetric objective)
must equal those of the full run. usage: python test_d4.py [float32]"""
import json
import os
import sys

os.environ.setdefault("LH_PERIOD_NM", "4800")
os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
import tio2  # noqa: E402
tio2.install(1200, 60.0)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine import cu  # noqa: E402
import d4_yee as d4  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dt = torch.float32 if "float32" in sys.argv else torch.float64
dev = "cuda"
fit = json.load(open("k0n0_coarse_tio2.json"))["60"]
ei, coef, _ = tio2.fit_poles(60, 0.42)


def make_cy():
    cy = cu.CudaYee(yt.Simulation(yt.Grid(60, 0.42), dev, dtype=dt), fit["k0"], fit["n0"])
    cy.set_poles(coef, fit["m"])
    return cy


cyf = make_cy()
P, N = cyf.g.nz + 1, cyf.g.n
Nq = N // 2
cyq = d4.quarter_cy(make_cy(), Nq)
a, b = cu.interior_interval(cyf)
lo, hi = a + 4, b - 4
act = (lo - 3, hi + 3)
gen = torch.Generator(device=dev).manual_seed(0)
r = lambda *s: torch.rand(*s, device=dev, generator=gen, dtype=dt)
M = Nq + 1
q = {}
for k, p in (("Sx", P), ("Sy", P), ("Sz", P - 1)):
    t = torch.full((1, p, M, M), 0.5, device=dev, dtype=dt)
    t[:, lo:hi + 1] += 0.1 * r(1, hi - lo + 1, M, M)
    q[k] = t.sqrt()
od = torch.zeros(1, P, 12, M, M, device=dev, dtype=dt)
od[:, lo:hi + 1] = 0.005 * (r(1, hi - lo + 1, 12, M, M) - 0.5)
for k, p in (("Wx", P), ("Wy", P), ("Wz", P - 1)):
    w = torch.zeros(1, p, M, M, device=dev, dtype=dt)
    w[:, lo + 2:hi - 1] = 0.3 + 0.2 * r(1, hi - lo - 3, M, M)
    q[k] = w
# OD on the mirror planes must itself be symmetric: project once (the quarter run would do the same)
odl = F.pad(od, (d4.GH,) * 4)
d4._mirror_od(odl, Nq, 0)
d4._mirror_od(odl, Nq, 1)
q["OD"] = odl[..., d4.GH:d4.GH + M, d4.GH:d4.GH + M].contiguous()
names = ["Sx", "Sy", "Sz", "OD", "Wx", "Wy", "Wz"]
even = [(s[0], s[1], 0, s[3], 0) for s in d4._E]
specs = dict(Sx=even[0], Sy=even[1], Sz=even[2], Wx=even[0], Wy=even[1], Wz=even[2])
wq = r(1, cyf.dft.shape[1], 2, M, M)
wgt = torch.stack([d4.unfold(wq[:, :, c], N, (0, 1 - c, 0, c, 0)) for c in range(2)], 2)   # symmetric weights


def loss_of(E):
    return (wgt * (E.real ** 2 + E.imag ** 2)).sum()


def full_inputs(L):
    f = {k: d4.unfold(L[k], N, specs[k]) for k in specs}
    f["OD"] = d4.unfold_od(L["OD"], N)
    return f


Lf = {k: v.clone().requires_grad_(True) for k, v in q.items()}
fi = full_inputs(Lf)
Ef = cu.run_planes(cyf, fi["Sx"], fi["Sy"], fi["Sz"], None, fi["OD"], W=[fi["Wx"], fi["Wy"], fi["Wz"]],
                   reverse="auto", trace="device", active=act)
loss_of(Ef).backward()
Lq = {k: v.clone().requires_grad_(True) for k, v in q.items()}
Eq = d4.run_quarter(cyq, Nq, Lq["Sx"], Lq["Sy"], Lq["Sz"], Lq["OD"], [Lq["Wx"], Lq["Wy"], Lq["Wz"]],
                    trace="device", active=act)
Eu = d4.unfold_exit(Eq)
loss_of(Eu).backward()
rel = lambda x, y: float((x - y).abs().max() / y.abs().max())
print(f"{dt}, full cell {N}x{N}x{P}, quarter {M}x{M} (+ghosts), {cyf.g.steps} steps")
print("exit field (unfolded quarter vs full):", f"{rel(Eu.detach(), Ef.detach()):.2e}")
off = torch.ones(M, M, device=dev, dtype=torch.bool)
off[0], off[-1], off[:, 0], off[:, -1] = False, False, False, False                    # OD: off-plane nodes
tol_e, tol_g = (1e-5, 5e-4) if dt == torch.float32 else (1e-12, 1e-11)
assert rel(Eu.detach(), Ef.detach()) < tol_e, "Quarter exit differs from the full cell"
out = []
for k in names:
    gq, gf = Lq[k].grad, Lf[k].grad
    if k == "OD":
        gq, gf = gq[..., off], gf[..., off]
    error = rel(gq, gf)
    assert error < tol_g, (k, error)
    out.append(f"{k} {error:.1e}")
print("gradients wrt the quarter inputs:", "  ".join(out))
