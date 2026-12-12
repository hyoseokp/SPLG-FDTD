"""Data of the Fig. 1 draft (fig1_edge_plot.py): permittivity on the grid edges of one window of a real held-out stack. Edge permittivity at 540 nm: 1 / K_loc + W (eps_ref - eps_inf).
usage: LH_LAMBDAS_NM=... python fig1_edge_draft.py DATA OUTDIR [SEED KZ J I]"""
import sys
DATA, OUT = sys.argv[1:3]
PICKED = [int(v) for v in sys.argv[3:7]]
sys.argv = [sys.argv[0], DATA, "x"]
import numpy as np, torch
import classical_offdiag as cf
from classical_offdiag import ts, cm, sin, yt

dev = "cuda"
rho, *_, seed, meta = ts.load(DATA)
co = ts.Coarse(dev)
net = ts.ClosureSiN().to(dev)
net.load_state_dict(torch.load("_closure_sin/closure.pt", map_location=dev))
k0, E1, E0 = cm.grid_spec(60)["k_slab"][0], sin.eps_ref(), cm.EPS_SIO2


def find():
    """Mid-layer window with one oblique interface and a 4- or 5-of-9 cell near its centre."""
    best = None
    for v in np.flatnonzero(seed % 10 == 0)[:48]:
        for kz in (8, 24, 40, 56):
            s = rho[v, 3 * kz - 9:3 * kz + 9].numpy()
            if np.ptp(s, axis=0).max() > 0 or ((s > 0) & (s < 1)).any():  # binary and uniform along z around the plane
                continue
            p = s[0].astype(float)
            for j in range(34):
                for i in range(34):
                    q = p[3 * j:3 * j + 18, 3 * i:3 * i + 18]
                    f = q.reshape(6, 3, 6, 3).mean((1, 3))[2:4, 2:4]
                    dx, dy = np.diff(q, axis=1), np.diff(q, axis=0)
                    g = np.take(np.take(p, range(3 * j - 9, 3 * j + 27), 0, mode="wrap"), range(3 * i - 9, 3 * i + 27), 1, mode="wrap")
                    gx, gy = np.diff(g, axis=1), np.diff(g, axis=0)       # 180 nm margin: no other structure near the window
                    one = abs(gx).sum() - abs(gx.sum()) + abs(gy).sum() - abs(gy.sum())                 # 0: a monotone edge
                    sc = -3 * one - 30 * abs(q.mean() - 0.5) - abs(abs(dx).sum() - 17) - abs(abs(dy).sum() - 10) - 20 * np.abs(f - 0.5).min()
                    if best is None or sc > best[0]:
                        best = (sc, int(seed[v]), kz, j, i)
    return best


if not PICKED:
    b = find()
    print("window (score, seed, kz, j, i)", b)
    PICKED = b[1:]
sd, kz, j, i = PICKED
v = int(np.flatnonzero(seed == sd)[0])
with torch.no_grad():
    r = rho[v:v + 1].to(dev).float()
    T, W = co.classical(r)
    TL, WL = ts.apply_closure(net, r, T, W, co.eps_inf)
    edge = lambda T, W: [(1 / d + w * (E1 - co.eps_inf))[0, k0 + kz].cpu().numpy() for d, w in zip(yt.oct_diagonals(T), W)][:2]
    C, L = edge(T, W), edge(TL, WL)
p = rho[v, 3 * kz].numpy().astype(float)
n3 = lambda a, ax: (2 * np.roll(a, 0, ax) + np.roll(a, -1, ax) + 2 * np.roll(a, 1, ax) + np.roll(a, 2, ax)) / 6       # node average, 60 nm
c3 = lambda a, ax: (a + np.roll(a, -1, ax) + np.roll(a, -2, ax)) / 3
sx, sy = c3(n3(p, 0), 1)[::3, ::3], c3(n3(p, 1), 0)[::3, ::3]
M = [E0 + s * (E1 - E0) for s in (sx, sy)]                                # arithmetic mean around every edge
win = lambda a, x: a[j:j + (7 if x else 6), i:i + (6 if x else 7)]
for name, X in (("smoothing", C), ("network", L)):
    d = np.concatenate([(100 * (win(X[c], c == 0) / win(M[c], c == 0) - 1)).ravel() for c in (0, 1)])
    print(name, "change from the scalar mean, %: min, max, 5/50/95 percentile", np.round([d.min(), d.max(), *np.percentile(d, [5, 50, 95])], 1))
d = np.concatenate([(100 * (win(L[c], c == 0) / win(C[c], c == 0) - 1)).ravel() for c in (0, 1)])
print("network against smoothing, %", np.round([d.min(), d.max(), *np.percentile(d, [5, 50, 95])], 1))
np.savez(f"{OUT}/edge_window.npz", q=p[3 * j:3 * j + 18, 3 * i:3 * i + 18], big=np.take(np.take(p, range(3 * j - 6, 3 * j + 24), 0, mode="wrap"), range(3 * i - 6, 3 * i + 24), 1, mode="wrap"),
         **{f"{k}{c}": win(X[c], c == 0) for k, X in (("M", M), ("C", C), ("L", L)) for c in (0, 1)}, E=[E1, E0], window=PICKED)
