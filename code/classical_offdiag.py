"""Classical 60 nm model with the off-diagonal permittivity held at its 540 nm value. The poles of the solver couple to the
diagonal only (one weight per edge), so extrapolating the off-diagonal entries to eps_inf (sin.coarse_classical_fast)
leaves them without the dispersive part that should bring them back in the visible.

  classical   T = inv(E + B dE), full slope tensor B (the published baseline)
  fixed       T = inv(E + diag(B) dE): off-diagonal entries of E(540 nm)
  diagonal    T = inv(diag(E + B dE)): no off-diagonal coupling

usage: LH_LAMBDAS_NM=... python classical_offdiag.py DATA OUT.npz [N]"""
import sys

DATA, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 48
sys.argv = sys.argv[:1]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_sin as ts  # noqa: E402
import common as cm  # noqa: E402
import metrics as mt  # noqa: E402
import prep_cuda  # noqa: E402
import sin  # noqa: E402
import tio2  # noqa: E402
import yee3d_torch as yt  # noqa: E402

dev = "cuda"
IJ = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def mat(T6):
    """(..., 8, 6, N, N) six-vectors on axis 3 -> (..., 3, 3)."""
    t = T6.movedim(3, -1).double()
    return t[..., [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(*t.shape[:-1], 3, 3)


def vec(M):
    return torch.stack([M[..., i, j] for i, j in IJ], 3).float()


def parts(co, r):
    """E(540 nm) (B, P, 8, N, N, 3, 3) and the diagonal slopes Bd (B, P, 8, 3, N, N)."""
    s = cm.grid_spec(60)
    T, Bd = prep_cuda.classical(r, tio2._smoothed(r, 0.5), co.P, s["k_slab"][0], sin.eps_ref(), sin.eps_ref(), cm.EPS_SIO2,
                                eps_bg=cm.EPS_SIO2, k_air=s["k_air"])
    return torch.linalg.inv(mat(T)), Bd


def fixed(co, r):
    E, Bd = parts(co, r)
    D = torch.diag_embed(Bd.movedim(3, -1).double()) * (co.eps_inf - sin.eps_ref())
    return vec(torch.linalg.inv(E + D)), yt.oct_diagonals(Bd)


if __name__ == "__main__":
    rho, R, o20, o10, seed, meta = ts.load(DATA)
    va = np.flatnonzero(seed % 10 == 0)[:N]
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 60, cm.LAMBDAS_NM)), 2 * ts.KEEP + 1).numpy()
    co = ts.Coarse(dev)
    net = ts.ClosureSiN().to(dev)
    net.load_state_dict(torch.load("_closure_sin/closure.pt", map_location=dev))
    lam = np.array(cm.LAMBDAS_NM)
    err = {}
    with torch.no_grad():
        for n, v in enumerate(va):
            r, t = rho[v:v + 1].to(dev).float(), R[v:v + 1].to(dev)
            T, W = co.classical(r)
            E = torch.linalg.inv(mat(T))
            Tf, Wf = fixed(co, r)
            if n == 0:
                E5, _ = parts(co, r)
                a, b, c = E5[..., 0, 1], E[..., 0, 1], torch.linalg.inv(mat(Tf))[..., 0, 1]
                big = a.abs() > 0.05
                print(f"eps_xy where |eps_xy(540)| > 0.05: slope against eps_xy(540): classical {float((a * b)[big].sum() / (a * a)[big].sum()):+.3f}, fixed {float((a * c)[big].sum() / (a * a)[big].sum()):+.3f}")
                print("diagonals equal:", float((torch.linalg.inv(mat(Tf)) - E).diagonal(dim1=-2, dim2=-1).abs().max()), "W equal:", max(float((x - y).abs().max()) for x, y in zip(W, Wf)),
                      "eig T fixed", [round(float(f(torch.linalg.eigvalsh(mat(Tf).cpu().reshape(-1, 3, 3)))), 4) for f in (torch.min, torch.max)])
            Td = vec(torch.linalg.inv(torch.diag_embed(E.diagonal(dim1=-2, dim2=-1))))
            TL, WL = ts.apply_closure(net, r, T, W, co.eps_inf)
            for k, (x, w) in dict(classical=(T, W), fixed=(Tf, Wf), diagonal=(Td, W), learned=(TL, WL)).items():
                err.setdefault(k, []).append(mt.rel_error(co.orders(x, list(w)), t, mask)[0].cpu().numpy())
            print(int(seed[v]), meta[v]["family"], {k: round(100 * float(x[-1].mean()), 1) for k, x in err.items()}, flush=True)
            np.savez(OUT, lambdas=lam, seed=seed[va[:n + 1]], **{k: np.array(x) for k, x in err.items()})
    err["yee20"] = mt.rel_error(o20[va], R[va], mask).numpy()
    for k, x in err.items():
        x = np.array(x)
        print(f"{k:10s} mean {100 * x.mean():5.2f}  p90 {100 * np.quantile(x, 0.9):5.2f}  420 nm {100 * x[:, np.abs(lam - 420).argmin()].mean():5.2f}")
