"""Bloch faces: (1) theta = 0 equals the periodic run; (2) unit cell with theta = 2 pi / 3 equals the 3 x 1 supercell; (3) adjoint
against finite differences; (4) oblique slab, s and p, against the transfer matrix."""
import math
import numpy as np, torch
import solver as sv, common as cm
dev, f64 = "cuda", torch.float64
sv.install(H_nm=360, T_fs=12.0, period_nm=600, lam=np.array([500., 700, 1000]))
g = torch.Generator().manual_seed(0)
eps = (1 + 5 * torch.rand(2, 126, 30, 30, generator=g, dtype=f64)).to(dev)
eps[:, :54], eps[:, 72:] = 2.0, 1.0
s = sv.Solver(60, dtype=f64); P = s.g.nz + 1
T = sv.classical(eps, P)
pr = torch.stack([s.profile([(0, 0, 0., 1., .4)]), s.profile([(1, 0, .2, .3, 1.)])])
a = s.run(T, pr)
s.set_bloch(np.zeros((2, 2)))
print("(1) zero phase against periodic:", float((s.run(T, pr.to(torch.complex128)) - a).abs().max() / a.abs().max()))
for ax in (0, 1):
    th = np.zeros((1, 2)); th[0, ax] = 2 * math.pi / 3
    s.set_bloch(th)
    pol = torch.tensor([1., .5], device=dev).view(1, 2, 1, 1)
    o = s.orders(s.run(T[:1], pol * s.bloch_phase()))[0]
    # supercell with three cells along both axes; a wave exp(i k x): cos and sin runs
    sv.install(H_nm=360, T_fs=12.0, period_nm=1800, lam=np.array([500., 700, 1000]))
    S3 = sv.Solver(60, dtype=f64); T3 = T[:1].repeat(1, 1, 1, 1, 3, 3)
    m = (1, 0) if ax == 0 else (0, 1)
    c, si = [S3.run(T3, S3.profile([(*m, ph, 1., .5)])[None]) for ph in (0., -math.pi / 2)]
    O3 = sv.mt.orders_native(c + 1j * si, 60) / S3.e_ref()[None, :, None, None, None]
    sv.install(H_nm=360, T_fs=12.0, period_nm=600, lam=np.array([500., 700, 1000]))
    r = max(abs(complex(o[f, p, my, mx]) - complex(O3[0, f, p, 3 * my + m[1], 3 * mx + m[0]])) for f in range(3) for p in range(2) for my in (-1, 0, 1) for mx in (-1, 0, 1))
    print(f"(2) supercell, phase along {'xy'[ax]}: largest difference {r:.1e} of order amplitudes up to {float(o.abs().max()):.2f}")
th = np.array([[0.7, -1.1], [2.0, 0.4]])
for sp in (0, 180):
    s = sv.Solver(60, sponge_nm=sp, dtype=f64); s.set_bloch(th)
    prof = s.bloch_phase() * torch.tensor([[1., .3], [.2, 1.]], device=dev).view(2, 2, 1, 1)
    G = torch.randn(2, 3, 2, 10, 10, dtype=torch.complex128, device=dev, generator=torch.Generator(dev).manual_seed(1))
    J = lambda t: (s.run(t, prof) * G.conj()).real.sum()
    T1 = T.clone().requires_grad_(True); J(T1).backward()
    d = torch.randn(T.shape, dtype=f64, device=dev, generator=torch.Generator(dev).manual_seed(2)) * T[:, :, :, :1]
    with torch.no_grad():
        fd = float(J(T + 1e-5 * d) - J(T - 1e-5 * d)) / 2e-5
    print(f"(3) Bloch adjoint (absorber {sp} nm) / finite difference - 1 = {float((T1.grad * d).sum()) / fd - 1:.1e}")


def tmm(kx, lam, n, d, p, n0=cm.N_SIO2, n2=1.0):
    """Transmitted over incident transverse E of a slab (s: p = False), all for exp(-i w t)."""
    k0 = 2 * np.pi / lam
    q = [np.sqrt((k0 * m) ** 2 - kx ** 2 + 0j) for m in (n0, n, n2)]
    Y = [k0 * m ** 2 / v if p else v / k0 for m, v in zip((n0, n, n2), q)]        # transverse admittances
    b = q[1] * d
    B, C = np.cos(b) - 1j * np.sin(b) * Y[2] / Y[1], Y[2] * np.cos(b) - 1j * np.sin(b) * Y[1]
    return 2 * Y[0] / (Y[0] * B + C)


lam = np.linspace(600, 1600, 21)
for deg in (20, 40):
    for n in (2.0, 3.48):
        sv.install(H_nm=600, T_fs=250.0, period_nm=180, lam=lam)
        kx = 2 * np.pi / 1000 * cm.N_SIO2 * math.sin(math.radians(deg))             # the angle in silica at 1000 nm
        line = []
        for dx in (60, 20):
            s = sv.Solver(dx); s.set_bloch(np.array([[kx * 180, 0.0]]))
            for p in (False, True):
                w = torch.tensor([1., 0.] if p else [0., 1.], device=dev).view(1, 2, 1, 1) * s.bloch_phase()
                def run(nl, ns):
                    e = torch.full(((cm.Z_HI_NM - cm.Z_LO_NM) // 20, 9, 9), cm.EPS_SIO2)
                    k = -cm.Z_LO_NM // 20
                    e[k:k + 30], e[k + 30:] = nl ** 2, ns ** 2
                    with torch.no_grad():
                        E = s.run(sv.classical(e[None].to(dev), s.g.nz + 1), w) if dx == 60 else s.run_reference(e, w)
                    return s.orders(E)[0, :, 0 if p else 1, 0, 0].abs().cpu().numpy()
                t = run(n, 1.0) / run(cm.N_SIO2, cm.N_SIO2)
                ref = np.abs(tmm(kx, lam, n, 600., p))
                ok = (lam * kx / 2 / np.pi < 0.9) & (lam >= sv.MIN_PPW * 60 * n)
                line.append(f"{dx} nm {'p' if p else 's'} {np.mean(np.abs(t - ref)[ok]) / np.mean(ref[ok]):.4f} ({ok.sum()})")
        print(f"(4) {deg} deg, n = {n}: relative error of |t| ", "  ".join(line), flush=True)
