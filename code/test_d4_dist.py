"""Validation of the quarter cut into y strips (d4_yee.run_quarter_strips, all strips in one process with
dist_yee.LocalComm) against the undivided quarter (run_quarter) and the full periodic cell (run_planes): random
mirror-symmetric inputs with the production physics of the coarse SiN solver (K0 / N0 stencils, octant couplings,
poles with M, active planes, reverse reconstruction), exit field and gradients with respect to the quarter inputs.
usage: python test_d4_dist.py [float32]"""
import json
import os
import sys

os.environ.setdefault("LH_PERIOD_NM", "2880")
os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
import sin  # noqa: E402
sin.install(3840, 130.0)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine import cu  # noqa: E402
import d4_yee as d4  # noqa: E402
import dist_yee as dy  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dt = torch.float32 if "float32" in sys.argv else torch.float64
dev = "cuda"
fit = json.load(open("k0n0_coarse_sin.json"))["60"]
ei, coef, _ = sin.fit_poles(60, fit["dt"])


def make_cy():
    cy = cu.CudaYee(yt.Simulation(yt.Grid(60, fit["dt"]), dev, dtype=dt), fit["k0"], fit["n0"])
    cy.set_poles(coef, fit["m"])
    return cy


cyf = make_cy()
P, N = cyf.g.nz + 1, cyf.g.n
Nq = N // 2
M = Nq + 1
a, b = cu.interior_interval(cyf)
k0, k1 = cyf.g.spec["k_slab"]
lo, hi = k0 - 1, k1 + 1
act = (lo - 3, hi + 3)
gen = torch.Generator(device=dev).manual_seed(0)
r = lambda *s: torch.rand(*s, device=dev, generator=gen, dtype=dt)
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
odl = F.pad(od, (d4.GH,) * 4)                                     # mirror-symmetric OD on the planes
d4._mirror_od(odl, Nq, 0)
d4._mirror_od(odl, Nq, 1)
q["OD"] = odl[..., d4.GH:d4.GH + M, d4.GH:d4.GH + M].contiguous()
names = ["Sx", "Sy", "Sz", "OD", "Wx", "Wy", "Wz"]
specs = dict(Sx=d4._E[0], Sy=d4._E[1], Sz=d4._E[2], Wx=d4._E[0], Wy=d4._E[1], Wz=d4._E[2])
specs = {k: (s[0], s[1], 0, s[3], 0) for k, s in specs.items()}
wq = r(1, cyf.dft.shape[1], 2, M, M)
wgt = torch.stack([d4.unfold(wq[:, :, c], N, (0, 1 - c, 0, c, 0)) for c in range(2)], 2)   # symmetric weights
rel = lambda x, y: float((x - y).abs().max() / y.abs().max())
off = torch.ones(M, M, device=dev, dtype=torch.bool)
off[0], off[-1], off[:, 0], off[:, -1] = False, False, False, False


def loss_of(E):
    return (wgt * (E.real ** 2 + E.imag ** 2)).sum()


def grads(L):
    return {k: L[k].grad for k in names}


# full periodic cell
Lf = {k: v.clone().requires_grad_(True) for k, v in q.items()}
fi = {k: d4.unfold(Lf[k], N, specs[k]) for k in specs}
fi["OD"] = d4.unfold_od(Lf["OD"], N)
Ef = cu.run_planes(cyf, fi["Sx"], fi["Sy"], fi["Sz"], None, fi["OD"], W=[fi["Wx"], fi["Wy"], fi["Wz"]],
                   reverse="auto", trace="device", active=act)
loss_of(Ef).backward()
gf = grads(Lf)
# undivided quarter
cyq = d4.quarter_cy(make_cy(), Nq)
Lq = {k: v.clone().requires_grad_(True) for k, v in q.items()}
Eq = d4.run_quarter(cyq, Nq, Lq["Sx"], Lq["Sy"], Lq["Sz"], Lq["OD"], [Lq["Wx"], Lq["Wy"], Lq["Wz"]], trace="device", active=act)
loss_of(d4.unfold_exit(Eq)).backward()
gq = grads(Lq)
print(f"{dt}, full cell {N}x{N}x{P}, quarter {M}x{M}, {cyf.g.steps} steps")
print("quarter vs full cell: exit", f"{rel(d4.unfold_exit(Eq).detach(), Ef.detach()):.1e}", " grads",
      "  ".join(f"{k} {rel(gq[k][..., off] if k == 'OD' else gq[k], gf[k][..., off] if k == 'OD' else gf[k]):.1e}" for k in names))
tol_e, tol_g = (1e-5, 5e-4) if dt == torch.float32 else (1e-12, 1e-11)
assert rel(d4.unfold_exit(Eq.detach()), Ef.detach()) < tol_e, "Quarter exit differs from the full cell"
for k in names:
    q_grad, full_grad = (gq[k][..., off], gf[k][..., off]) if k == "OD" else (gq[k], gf[k])
    assert rel(q_grad, full_grad) < tol_g, (k, rel(q_grad, full_grad))
for S in (1, 2, 3, 4):
    d4s = d4.D4Strips(dy.LocalComm(), [make_cy() for _ in range(S)], Nq, range(S), S)
    Ls = {k: v.clone().requires_grad_(True) for k, v in q.items()}
    inputs = []
    for r0, r1 in d4s.rows:
        sl = lambda t: t[..., r0:r1, :]
        inputs.append((sl(Ls["Sx"]), sl(Ls["Sy"]), sl(Ls["Sz"]), sl(Ls["OD"]), (sl(Ls["Wx"]), sl(Ls["Wy"]), sl(Ls["Wz"]))))
    Es = torch.cat(d4.run_quarter_strips(d4s, inputs, trace="device", active=act), -2)
    loss_of(d4.unfold_exit(Es)).backward()
    gs = grads(Ls)
    assert rel(Es.detach(), Eq.detach()) < tol_e, ("strip exit", S)
    for k in names:
        assert rel(gs[k], gq[k]) < tol_g, (S, k, rel(gs[k], gq[k]))
    print(f"{S} strips {[r1 - r0 for r0, r1 in d4s.rows]} vs quarter: exit {rel(Es.detach(), Eq.detach()):.1e} "
          f"(bit-identical {torch.equal(Es.detach(), Eq.detach())})  grads",
          "  ".join(f"{k} {rel(gs[k], gq[k]):.1e}" for k in names),
          "| vs full cell: exit", f"{rel(d4.unfold_exit(Es).detach(), Ef.detach()):.1e}", "grads max",
          f"{max(rel(gs[k][..., off] if k == 'OD' else gs[k], gf[k][..., off] if k == 'OD' else gf[k]) for k in names):.1e}",
          flush=True)
