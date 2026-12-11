"""Octant tensors from electrostatic condensation (Schur complement of the fine potentials) instead of subpixel smoothing
or the network, evaluated on the held-out SiN stacks of train_sin with the same solver, poles and metric.

Fine problem: 10 nm cells (a 20 nm voxel = 2, an octant of the 60 nm grid = 3 per axis), potentials on nodes,
e = E + grad(phi) on edges, energy sum over cells of eps_cell * mean of the 4 parallel edges of e^2 (the edge average
of the reference grids). Effective tensors of every octant:
  dirichlet  phi = 0 on the octant boundary (A - B D^-1 B^T on the octant alone)
  periodic   phi periodic over the octant
  neumann    uniform flux through the octant boundary (compliance, lower bound)
  global     phi of the whole periodic stack for three mean fields (real surroundings); per octant the mean fields F and
             the energies Q of the three solutions give eps = F^-T Q F^-1 (symmetric positive definite)
  global_d   same solutions, eps = <D> F^-1, symmetrized
The slope with respect to eps_SiN (central difference) carries eps to eps_inf and gives the pole weights, exactly as in
the classical model.

usage: LH_LAMBDAS_NM=... python static_octant.py DATA OUT.npz [--n 48] [--modes ...] [--test]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--modes", default="dirichlet,periodic,neumann,global,global_d")
ap.add_argument("--test", action="store_true")
a = ap.parse_args()

import train_sin as ts  # noqa: E402  (installs the SiN layout)
import common as cm  # noqa: E402
import metrics as mt  # noqa: E402
import sin  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev, H = "cuda", 3                                    # cells of 10 nm per octant side
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
DE = 0.05                                             # step of the slope in eps_SiN


# ------------------------------------------------------------------ octant alone: batched dense condensation
def _local_ops(bc):
    """G (ncell*12, nphi): edge fields of every cell from the free potentials; U (ncell*12, 3): from the mean field."""
    n = H + 1
    node = lambda i, j, k: (i % H) * H * H + (j % H) * H + k % H if bc == "periodic" else i * n * n + j * n + k
    nn = H ** 3 if bc == "periodic" else n ** 3
    G, U = torch.zeros(H ** 3 * 12, nn, dtype=torch.float64), torch.zeros(H ** 3 * 12, 3, dtype=torch.float64)
    r = 0
    for k in range(H):                                # (x, y, z) = (i, j, k); cells stored [z, y, x]
        for j in range(H):
            for i in range(H):
                for c in range(3):
                    for s in (0, 1):
                        for t in (0, 1):
                            p = [i, j, k]
                            o = [d for d in range(3) if d != c]
                            p[o[0]] += s
                            p[o[1]] += t
                            q = list(p)
                            q[c] += 1
                            G[r, node(*q)] += 1
                            G[r, node(*p)] -= 1
                            U[r, c] = 1
                            r += 1
    if bc == "dirichlet":
        free = [node(i, j, k) for i in range(1, H) for j in range(1, H) for k in range(1, H)]
    else:
        free = list(range(1, nn))                     # constant removed
    return G[:, free].to(dev), U.to(dev)


_OPS = {}


def condense(e, bc):
    """e (M, H^3) cell permittivities [z, y, x] -> (M, 3, 3) effective permittivity."""
    if bc not in _OPS:
        _OPS[bc] = _local_ops(bc)
    G, U = _OPS[bc]
    out = []
    for x in e.double().split(20000):
        w = x.repeat_interleave(12, 1) / (4 * H ** 3)                        # energy weights, volume normalized
        D = torch.einsum("ra,mr,rb->mab", G, w, G)
        if bc == "neumann":                                                  # load: uniform flux; response: <e>
            # minimize 1/2 phi D phi - s.<grad phi>: <grad phi> = L D^-1 L^T s, L = mean gradient
            L = U.T @ G / (4 * H ** 3)
            C = L @ torch.linalg.solve(D, L.T.expand(len(x), -1, -1))
            out.append(torch.linalg.inv(C))
        else:
            A = torch.einsum("ra,mr,rb->mab", U, w, U)
            B = torch.einsum("ra,mr,rb->mab", U, w, G)
            out.append(A - B @ torch.linalg.solve(D, B.transpose(1, 2)))
    return torch.cat(out)


# ------------------------------------------------------------------ whole stack: preconditioned CG
def dp(x, ax):
    return torch.roll(x, -1, ax) - x


def dm(x, ax):
    return x - torch.roll(x, 1, ax)


AX = (2, 1, 0)                                        # array axis of x, y, z for [z, y, x]


def edge_eps(e):
    """Edge permittivities (mean of the 4 cells around each edge) from cells e [z, y, x], periodic."""
    out = []
    for c in range(3):
        v = e
        for d in range(3):
            if d != c:
                v = 0.5 * (v + torch.roll(v, 1, AX[d]))
        out.append(v)
    return out


def solve_global(e, tol=1e-5, phi0=None):
    """Potentials of the three mean fields; CG preconditioned by the constant-coefficient Laplacian (FFT)."""
    ee = edge_eps(e)
    s = e.shape
    lam = [2 - 2 * torch.cos(2 * np.pi * torch.arange(n, device=dev) / n) for n in s]
    L = lam[0][:, None, None] + lam[1][None, :, None] + lam[2][None, None, :s[2] // 2 + 1]
    L[0, 0, 0] = 1
    pre = lambda r: torch.fft.irfftn(torch.fft.rfftn(r) / L, s=s)
    Aop = lambda p: -sum(dm(ee[c] * dp(p, AX[c]), AX[c]) for c in range(3))
    sol, its = [], []
    for c in range(3):
        b = dm(ee[c], AX[c])
        x = torch.zeros_like(e) if phi0 is None else phi0[c].clone()
        r = b - Aop(x)
        bn = torch.linalg.vector_norm(b)
        if bn < 1e-6:
            sol.append(x)
            its.append(0)
            continue
        z = pre(r)
        p, rz = z, (r * z).sum()
        for it in range(200):
            q = Aop(p)
            al = rz / (p * q).sum()
            x = x + al * p
            r = r - al * q
            if torch.linalg.vector_norm(r) < tol * bn:
                break
            z = pre(r)
            rz2 = (r * z).sum()
            p, rz = z + rz2 / rz * p, rz2
        sol.append(x)
        its.append(it + 1)
    return sol, its


def pool(v):
    return torch.nn.functional.avg_pool3d(v[None, None], H)[0, 0]


def four(v, c):
    """Mean over the 4 c-edges of every cell of an edge quantity."""
    for d in range(3):
        if d != c:
            v = 0.5 * (v + torch.roll(v, -1, AX[d]))
    return v


def octants_global(e, sol):
    """(F, Q, Dm) per octant block: F[c, i] mean field c of load i, Q[i, j] mean energy, Dm[c, i] mean flux."""
    f = [[dp(sol[i], AX[c]) + (1.0 if i == c else 0.0) for c in range(3)] for i in range(3)]
    F = torch.stack([torch.stack([pool(four(f[i][c], c)) for i in range(3)], -1) for c in range(3)], -2)
    Dm = torch.stack([torch.stack([pool(e * four(f[i][c], c)) for i in range(3)], -1) for c in range(3)], -2)
    Q = torch.zeros_like(F)
    for i in range(3):
        for j in range(i, 3):
            Q[..., i, j] = Q[..., j, i] = pool(e * sum(four(f[i][c] * f[j][c], c) for c in range(3)))
    return F.double(), Q.double(), Dm.double()


# ------------------------------------------------------------------ solver inputs
PADZ = 24                                             # silica cells above and below the stack (octant aligned, 240 nm)


def cells(rho, es):
    d = rho.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2)
    e = cm.EPS_SIO2 + d * (es - cm.EPS_SIO2)
    pad = e.new_full((PADZ, *e.shape[1:]), cm.EPS_SIO2)
    return torch.cat([pad, e, pad])


def blocks(e):
    Z, Y, X = [s // H for s in e.shape]
    return e.reshape(Z, H, Y, H, X, H).permute(0, 2, 4, 1, 3, 5).reshape(Z * Y * X, H ** 3), (Z, Y, X)


def eps_blocks(rho, es, modes, phi=None):
    """{mode: (Z, Y, X, 3, 3)} effective permittivity of every 30 nm block."""
    e, out = cells(rho, es), {}
    b, shp = blocks(e)
    mixed = (b.amax(1) - b.amin(1)) > 1e-6
    for m in modes:
        if m.startswith("global"):
            continue
        t = b.double().mean(1)[:, None, None] * torch.eye(3, device=dev, dtype=torch.float64)
        t[mixed] = condense(b[mixed], m)
        out[m] = t.reshape(*shp, 3, 3)
    its = None
    if any(m.startswith("global") for m in modes):
        phi, its = solve_global(e, phi0=phi)
        F, Q, Dm = octants_global(e, phi)
        Fi = torch.linalg.inv(F)
        if "global" in modes:
            out["global"] = Fi.transpose(-1, -2) @ Q @ Fi
        if "global_d" in modes:
            t = Dm @ Fi
            out["global_d"] = 0.5 * (t + t.transpose(-1, -2))
    return out, phi, its


def solver_tensors(co, T0, E, B):
    """Whole-grid octant tensors and pole weights from the block tensors E (at eps_ref) and slopes B."""
    P, N = T0.shape[1], T0.shape[-1]
    k0 = cm.grid_spec(60)["k_slab"][0]
    # the poles act on the diagonal only, so only the diagonal is carried to eps_inf (see classical_offdiag.py)
    Bg = torch.diag_embed(B.diagonal(dim1=-2, dim2=-1))
    Ti = torch.linalg.inv(E + Bg * (co.eps_inf - sin.eps_ref()))
    T, Bd = T0.clone(), torch.zeros(1, P, 8, 3, N, N, device=dev)
    zb = PADZ // H
    nb = E.shape[0] - 2 * zb                          # blocks of the stack
    i = torch.arange(N, device=dev)
    for o, (bx, by, bz) in enumerate(yt._OCT):
        ix, iy = (2 * i - bx) % (2 * N), (2 * i - by) % (2 * N)
        kz = torch.arange(bz, nb // 2 + bz, device=dev)                        # nodes with this octant in the stack
        iz = zb + 2 * kz - bz
        for q, (r, s) in enumerate(PAIRS):
            T[0, k0 + kz, o, q] = Ti[iz][:, iy][:, :, ix][..., r, s].to(T.dtype)
            if q < 3:
                Bd[0, k0 + kz, o, q] = B[iz][:, iy][:, :, ix][..., r, r].to(T.dtype)
    W = [w.clamp_min(0) for w in yt.oct_diagonals(Bd)]
    kd = yt.oct_diagonals(T)
    over = max(float((w * co.eps_inf * k).max()) for w, k in zip(W, kd))
    W = [torch.minimum(w, 1 / (co.eps_inf * k)) for w, k in zip(W, kd)]        # cap of the network model
    return T, W, over


def octant_map(T0, mx):
    """1 for the octants (whole grid, shape of T0) whose block is flagged in mx (Z, Y, X, 3, 3: flag * identity)."""
    M, N = torch.zeros_like(T0), T0.shape[-1]
    k0, zb = cm.grid_spec(60)["k_slab"][0], PADZ // H
    nb, i = mx.shape[0] - 2 * zb, torch.arange(N, device=dev)
    for o, (bx, by, bz) in enumerate(yt._OCT):
        ix, iy = (2 * i - bx) % (2 * N), (2 * i - by) % (2 * N)
        kz = torch.arange(bz, nb // 2 + bz, device=dev)
        M[0, k0 + kz, o] = mx[zb + 2 * kz - bz][:, iy][:, :, ix][..., 0, 0].to(M.dtype)[:, None]
    return M


def smoothed_blocks(rho, es, n):
    """Subpixel smoothing of every block for a known normal n (tests)."""
    b, shp = blocks(cells(rho, es))
    b = b.double()
    P = torch.outer(n, n)
    I = torch.eye(3, device=dev, dtype=torch.float64)
    return (b.mean(1)[:, None, None] * (I - P) + (1 / (1 / b).mean(1))[:, None, None] * P).reshape(*shp, 3, 3)


def test():
    """Flat interfaces normal to x: the exact answer is arithmetic / harmonic averaging in every block."""
    rho = torch.zeros(12, 24, 24, device=dev)
    rho[:, :, 4:11] = 1
    es = sin.eps_ref()
    E, _, its = eps_blocks(rho, es, ["dirichlet", "periodic", "neumann", "global", "global_d"])
    ref = smoothed_blocks(rho, es, torch.tensor([1.0, 0, 0], device=dev, dtype=torch.float64))
    z = E["global"].shape[0] // 2
    print("flat interface, middle of a 240 nm layer, max |eps - exact| per mode, CG iterations", its)
    for m, t in E.items():
        print(f"  {m:10s} {float((t[z] - ref[z]).abs().max()):.2e}")
    e = cm.EPS_SIO2 + rho[0].repeat_interleave(2, 0).repeat_interleave(2, 1)[None].expand(12, -1, -1) * (es - cm.EPS_SIO2)
    F_, Q_, D_ = octants_global(e.contiguous(), solve_global(e.contiguous())[0])          # uniform along z
    Fi = torch.linalg.inv(F_)
    print(f"  global, z-uniform: energy {float((Fi.mT @ Q_ @ Fi - ref[z]).abs().max()):.2e}, flux {float((D_ @ Fi - ref[z]).abs().max()):.2e}")
    lo, hi = torch.linalg.eigvalsh(E["neumann"])[..., 0].min(), torch.linalg.eigvalsh(E["dirichlet"])[..., 2].max()
    print("eigenvalue range", float(lo), float(hi), "materials", cm.EPS_SIO2, es)
    r = (torch.rand(12, 24, 24, device=dev) > 0.5).float()
    E, _, _ = eps_blocks(r, es, ["dirichlet", "periodic", "neumann"])
    g = lambda p, q: float(torch.linalg.eigvalsh(E[p] - E[q]).min())
    print("bounds on random voxels: min eig(dirichlet - periodic) %.1e, (periodic - neumann) %.1e" % (g("dirichlet", "periodic"), g("periodic", "neumann")))


if __name__ == "__main__":
    if a.test:
        test()
        sys.exit()
    modes = a.modes.split(",")
    sys.argv = [sys.argv[0], a.data, a.out]           # classical_offdiag reads its own arguments on import
    import classical_offdiag as cf
    rho, truth, o20, o10, seed, meta = ts.load(a.data)
    va = np.flatnonzero(seed % 10 == 0)[:a.n]
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 60, cm.LAMBDAS_NM)), 2 * ts.KEEP + 1).numpy()
    co = ts.Coarse(dev)
    net = ts.ClosureSiN().to(dev)
    net.load_state_dict(torch.load(Path(__file__).with_name("_closure_sin") / "closure.pt", map_location=dev))
    ABL = ["classical_fixed"]
    err = {k: [] for k in ["classical", "learned"] + ABL + modes}
    share = []
    stat = {m: [] for m in modes}
    sec = []
    with torch.no_grad():
        for n_, v in enumerate(va):
            r, t = rho[v:v + 1].to(dev).float(), truth[v:v + 1].to(dev)
            ev = lambda T, W: mt.rel_error(co.orders(T, list(W)), t, mask)[0].cpu().numpy()
            T0, W0 = co.classical(r)
            TL, WL = ts.apply_closure(net, r, T0, W0, co.eps_inf)
            err["classical"].append(ev(T0, W0))
            err["learned"].append(ev(TL, WL))
            # octants without a material change inside: every static correction vanishes there
            b, shp = blocks(cells(r[0], 1.0 + cm.EPS_SIO2))
            mx = ((b.amax(1) - b.amin(1)) > 1e-6).double().reshape(shp)[..., None, None] * torch.eye(3, device=dev, dtype=torch.float64)
            M = octant_map(T0, mx)
            d = TL - T0
            share.append([float((d ** 2 * (1 - M)).sum() / (d ** 2).sum()), float(1 - M[:, 18:83].mean())])
            Tf, Wf = cf.fixed(co, r)
            err["classical_fixed"].append(ev(Tf, Wf))
            t0 = time.time()
            er = sin.eps_ref()
            E, phi, its = eps_blocks(r[0], er, modes)
            Ep, _, _ = eps_blocks(r[0], er + DE, modes, phi)
            Em, _, _ = eps_blocks(r[0], er - DE, modes, phi)
            torch.cuda.synchronize()
            sec.append(time.time() - t0)
            for m in modes:
                T, W, over = solver_tensors(co, T0, E[m], (Ep[m] - Em[m]) / (2 * DE))
                err[m].append(ev(T, W))
                dl, ds = (TL - T0).flatten().double(), (T - T0).flatten().double()
                wl = torch.cat([(x - y).flatten() for x, y in zip(WL, W0)]).double()
                ws = torch.cat([(x - y).flatten() for x, y in zip(W, W0)]).double()
                stat[m].append([float(dl @ ds / (dl.norm() * ds.norm())), float(ds.norm() / dl.norm()),
                                float(wl @ ws / (wl.norm() * ws.norm())), float(ws.norm() / wl.norm()), over])
            print(n_, int(seed[v]), meta[v]["family"], its, f"{sec[-1]:.1f}s", {k: round(100 * float(np.mean(x[-1])), 1) for k, x in err.items()}, flush=True)
            np.savez(a.out, lambdas=np.array(cm.LAMBDAS_NM), seed=seed[va[:n_ + 1]], family=np.array([meta[i]["family"] for i in va[:n_ + 1]]),
                     sec=np.array(sec), share=np.array(share), **{f"err_{k}": np.array(x) for k, x in err.items()}, **{f"stat_{k}": np.array(x) for k, x in stat.items()})
    print(json.dumps({k: dict(mean=round(100 * float(np.mean(x)), 2), p90=round(100 * float(np.quantile(x, 0.9)), 2)) for k, x in err.items()}, indent=1))
    print("share of |dT_learned|^2 in uniform octants, fraction of uniform octants", np.round(np.mean(share, 0), 3))
    print("stat: cos(dT, dT_learned), |dT|/|dT_learned|, cos(dW), |dW| ratio, max W/cap")
    for m in modes:
        print(m, np.round(np.mean(stat[m], 0), 3))
