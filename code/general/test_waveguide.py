"""Mode source, modal projection and lateral absorber: effective indices of a straight silicon guide from the phase between two lengths, power
conservation, higher-mode content, and independence of the domain width (absorber reflection)."""
import math, sys
import numpy as np, torch
import solver as sv, waveguide as wg, common as cm
lam = np.linspace(1500, 1600, 5)
def guide(w, h, n1, n=150, Z=None, n0=1.444):
    e = torch.full((n, n), n0**2); e[n//2 - h//2:n//2 - h//2 + h, n//2 - w//2:n//2 - w//2 + w] = n1**2
    return e
for name, w, h, n1 in (("Si 480 x 220 nm", 24, 11, 3.48), ("SiN 1000 x 400 nm", 50, 20, 2.0)):
    amp, port = {}, None
    for H in (600, 1800):
        sv.install(H_nm=H, T_fs=300.0, period_nm=3000, lam=lam)
        e2 = guide(w, h, n1)
        port = port or wg.Port(e2, 2)
        for dx in (60, 20):
            for sp in ((480, 720) if dx == 60 else (480,)):
                s = sv.Solver(dx, sponge_nm=sp)
                eps = e2[None].expand((cm.Z_HI_NM - cm.Z_LO_NM) // 20, -1, -1)
                with torch.no_grad():
                    amp[H, dx, sp] = port.amplitudes(s, wg.solve(s, eps, port.source(s)))[0].cpu().numpy()
    print(name, "mode solver neff", np.round(port.neff()[:, 0], 4), "modes", port.count)
    for key in ((60, 480), (60, 720), (20, 480)):
        r = amp[(1800, *key)][:, 0] / amp[(600, *key)][:, 0]
        k = 2 * np.pi / lam * 1200
        n = port.neff()[:, 0]; nf = n + (np.angle(r * np.exp(-1j * n * k))) / k
        o = np.abs(amp[(1800, *key)][:, 1:] / amp[(1800, *key)][:, :1]).max() if port.count > 1 else 0
        print(f"  {key[0]} nm, absorber {key[1]} nm: neff {np.round(nf, 4)}  power ratio over 1.2 um {np.round(np.abs(r)**2, 4)}  other mode {o:.4f}", flush=True)
