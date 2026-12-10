"""Growth rate of every mode of the solver with its absorbing layers, laterally homogeneous media: the one-step matrix for each lateral
wavevector, and its largest eigenvalue modulus. usage: python pml_modes.py"""
import json, math
from pathlib import Path
import numpy as np, torch
import solver as sv, common as cm, yee3d_torch as yt
C128 = torch.complex128


def step_matrix(eps, kx, ky, k0, n0, dt, cp):
    """eps: permittivity of the half planes (nz,); state (ex, ey, hz on nodes; ez, hx, hy on half planes; psi)."""
    nz = len(eps); P = nz + 1
    be, ae, bh, ah = cp
    e_half = torch.tensor(eps, dtype=torch.float64)
    en = torch.cat([e_half[:1], 0.5 * (e_half[1:] + e_half[:-1]), e_half[-1:]])
    st_ = [(1 / en).sqrt(), (1 / e_half).sqrt()]
    px, py = np.exp(1j * kx), np.exp(1j * ky)
    sizes = dict(ex=P, ey=P, ez=nz, hx=nz, hy=nz, hz=P, pex=P, pey=P, phx=nz, phy=nz)
    D = sum(sizes.values())
    I = torch.eye(D, dtype=C128); s, o = {}, 0
    for k, n in sizes.items():
        s[k] = I[o:o + n]; o += n                                         # (planes, D): all basis vectors at once
    W = {}
    def sten(a, c, along):
        key = (along, a.shape[0], id(c))
        if key not in W:                                                  # plane matrix of the stencil at (kx, ky), from the solver's own function
            n, m = a.shape[0], 5
            z = torch.zeros(n, n, m, m, dtype=torch.float64)
            z[torch.arange(n), torch.arange(n), 2, 2] = 1
            r = yt.stencil(z, torch.tensor(c, dtype=torch.float64), along)  # response at offset (y, x) to a unit at (2, 2)
            i = torch.arange(m) - 2
            ph = torch.tensor(np.exp(-1j * (ky * i.numpy()[:, None] + kx * i.numpy()[None, :])))
            W[key] = (r * ph).sum((-1, -2)).T
        return W[key] @ a
    inn = torch.ones(P, 1, dtype=torch.float64); inn[0] = inn[-1] = 0
    d_in = lambda h: torch.cat([0 * h[:1], h[1:] - h[:-1], 0 * h[:1]])
    xm, ym, xp, yp = (lambda a: a / px), (lambda a: a / py), (lambda a: a * px), (lambda a: a * py)
    ex, ey, ez, hx, hy, hz, pex, pey, phx, phy = s.values()
    v = lambda a: a.view(-1, 1)
    dhy, dhx = d_in(hy), d_in(hx)
    pex, pey = v(be) * pex + v(ae) * dhy, v(be) * pey + v(ae) * dhx
    gx, gy = ((hz - ym(hz)) - (dhy + pex)) * inn, ((dhx + pey) - (hz - xm(hz))) * inn
    gz = (hy - xm(hy)) - (hx - ym(hx))
    Sn, Sh = v(st_[0]), v(st_[1])
    ex = (ex + dt * Sn * sten(Sn * gx, k0, "x")) * inn
    ey = (ey + dt * Sn * sten(Sn * gy, k0, "y")) * inn
    ez = ez + dt * Sh * sten(Sh * gz, k0, "z")
    dey, dex = ey[1:] - ey[:-1], ex[1:] - ex[:-1]
    phx, phy = v(bh) * phx + v(ah) * dey, v(bh) * phy + v(ah) * dex
    cx, cy, cz = (yp(ez) - ez) - (dey + phx), (dex + phy) - (xp(ez) - ez), (xp(ey) - ey) - (yp(ex) - ex)
    hx, hy, hz = hx - dt * sten(cx, n0, "x"), hy - dt * sten(cy, n0, "y"), hz - dt * sten(cz, n0, "z")
    return torch.cat([ex, ey, ez, hx, hy, hz, pex, pey, phx, phy])


def growth(eps, k0, n0, dt, cp, ks):
    """(largest |eigenvalue| - 1, its frequency in rad per step, kx, ky)."""
    out = []
    for kx, ky in ks:
        w = np.linalg.eigvals(step_matrix(eps, kx, ky, k0, n0, dt, cp).numpy())
        i = np.argmax(np.abs(w)); out.append((abs(w[i]) - 1, abs(np.angle(w[i])), kx, ky))
    return max(out)


if __name__ == "__main__":
    fit = json.load(open(Path(__file__).with_name("k0n0_60_0.42.json")))
    sv.install(H_nm=360, T_fs=20.0, period_nm=1200, lam=np.linspace(600, 1600, 5))
    g = yt.Grid(60, fit["dt"]); nz = g.nz
    a, b = round(-cm.Z_LO_NM / 60), round((-cm.Z_LO_NM + cm.LAYER_NM) / 60)
    print("half planes", nz, "layer", a, b, "absorber", g.spec["pml"])
    med = dict(air=np.ones(nz), silica=np.full(nz, cm.EPS_SIO2), si=np.full(nz, 3.48 ** 2))
    s = np.ones(nz); s[:a] = cm.EPS_SIO2; s[a:b] = 3.48 ** 2; med["slab"] = s
    q = np.linspace(0, np.pi, 9); ks = [(x, y) for x in q for y in q if y <= x]
    z6 = [0.0] * 6
    for name, k0, n0 in (("plain Yee", z6, z6), ("K0 only", fit["k0"], z6), ("N0 only", z6, fit["n0"]), ("K0, N0", fit["k0"], fit["n0"])):
        for m, e in med.items():
            off = [c * 0 + (1 if i % 2 == 0 else 0) for i, c in enumerate(g.cpml("cpu", torch.float64))]
            off = [g.cpml("cpu", torch.float64)[0], 0 * g.cpml("cpu", torch.float64)[1], g.cpml("cpu", torch.float64)[2], 0 * g.cpml("cpu", torch.float64)[3]]
            r, r0 = growth(e, k0, n0, fit["dt"], g.cpml("cpu", torch.float64), ks), growth(e, k0, n0, fit["dt"], off, ks)
            print(f"{name:10s} {m:7s} growth per step {r[0]:+.2e} at omega dt {r[1]:.3f}, k = ({r[2]:.2f}, {r[3]:.2f});  without absorber {r0[0]:+.1e}", flush=True)
