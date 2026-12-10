"""Independent frequency-domain reference: rigorous coupled-wave analysis of one lamellar grating layer between two half spaces (grating
vector and plane of incidence along x), s (E along y) and p polarization, inverse-rule factorization for p."""
import numpy as np


def orders(lam, kx0, period, width, d, n_ridge, n_gap, n_sub, n_sup, pol, M=60):
    """Transmitted transverse E of the orders -M..M over the incident transverse E (substrate to superstrate), exp(-i w t)."""
    k0, N = 2 * np.pi / lam, 2 * M + 1
    m = np.arange(-M, M + 1)
    kx = (kx0 + 2 * np.pi * m / period) / k0
    K = np.diag(kx)
    f = width / period
    h = np.arange(-2 * M, 2 * M + 1)
    s = f * np.sinc(h * f)                                               # ridge centred at x = 0
    toep = lambda a, b: np.array([[(a - b) * s[i - j + 2 * M] + b * (i == j) for j in range(N)] for i in range(N)])
    E, A = toep(n_ridge ** 2, n_gap ** 2), toep(n_ridge ** -2, n_gap ** -2)
    q1, q2 = [np.sqrt(n ** 2 - kx ** 2 + 0j) for n in (n_sub, n_sup)]
    q1, q2 = [np.where(q.imag < 0, -q, q) for q in (q1, q2)]
    # u: tangential field (Ey or Hy); v = (1/i) du/dz' / (1 or eps): the other tangential field
    if pol == "s":
        G, Y1, Y2, B = K @ K - E, q1, q2, np.eye(N)
    else:
        Ai = np.linalg.inv(A)
        G, Y1, Y2, B = Ai @ (K @ np.linalg.inv(E) @ K - np.eye(N)), q1 / n_sub ** 2, q2 / n_sup ** 2, A
    w, W = np.linalg.eig(G)                                               # u'' = G u, z' = k0 z
    g = np.sqrt(w + 0j)
    g = np.where(g.real < 0, -g, g)
    X = np.exp(-g * k0 * d)
    V = B @ W @ np.diag(1j * g)                                           # v of exp(-g z): (1/i)(-g) = i g
    inc = (m == 0).astype(complex)
    I, O = np.eye(N), np.zeros((N, N))
    # unknowns r, c+, c-, t
    L = np.block([[-I, W, W * X, O], [np.diag(Y1), V, -V * X, O], [O, W * X, W, -I], [O, V * X, -V, -np.diag(Y2)]])
    x = np.linalg.solve(L, np.concatenate([inc, Y1 * inc, 0 * inc, 0 * inc]))
    r, t = x[:N], x[3 * N:]
    eff = np.sum((Y2.real / Y1[M].real) * np.abs(t) ** 2) + np.sum((Y1.real / Y1[M].real) * np.abs(r) ** 2)
    if pol == "p":
        t = t * Y2 / Y1[M]                                                # Hy -> Ex
    return m, t, eff


if __name__ == "__main__":
    for pol in "sp":
        for M in (20, 40, 80):
            m, t, e = orders(1500., 2 * np.pi / 1500 * 1.444 * np.sin(np.radians(25)), 900., 420., 480., 3.48, 1.0, 1.444, 1.0, pol, M)
            print(pol, M, "energy", round(e, 10), np.round(t[M - 1:M + 2], 5))
        # uniform layer against the transfer matrix value
        m, t, e = orders(1500., 0.0, 900., 900., 480., 2.0, 2.0, 1.444, 1.0, pol, 10)
        b = 2 * np.pi / 1500 * 2 * 480
        print("  uniform", t[10], 2 * 1.444 / (np.cos(b) * (1.444 + 1) - 1j * (2 + 1.444 / 2) * np.sin(b)), e)
