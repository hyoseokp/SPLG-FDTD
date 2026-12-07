"""Focusing efficiency of a D4 lens design from its normalized exit field (verify_lens_d4: exit_quarter_<dx>nm.npz,
Ex / e_inc in the air above the device): the field inside the aperture (r <= D/2) is mirror-unfolded to the full plane,
zero-padded (isolated lens) and propagated by the angular spectrum to the focal plane (f from the device top, the exit
plane 480 nm above it); efficiency = power within 3 Airy radii (1.83 lambda / NA) / power of the reference beam on the
aperture (scalar |Ex|^2, so the Fresnel loss at the silica / air interface is in the reference). The same number for an
ideal lens (unit amplitude, hyperbolic phase) is printed for comparison.
usage: python focal_efficiency.py DESIGN_DIR [dx_nm=10] [suffix]"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
dx = int(sys.argv[2]) if len(sys.argv) > 2 else 10
suf = sys.argv[3] if len(sys.argv) > 3 else ""
a = json.load(open(D / "history.json"))["args"]
z = np.load(D / f"exit_quarter_{dx}nm{suf}.npz")
Eq, lam = z["Ex"], z["lam_nm"].astype(float) * 1e-3                      # (F, M, M), um
h = dx * 1e-3
R, f = a["diam_um"] / 2, a["focal_um"]
NA = R / np.hypot(R, f)
zprop = f - 0.48
full = np.concatenate([Eq[:, :, :0:-1], Eq], 2)
full = np.concatenate([full[:, :0:-1], full], 1)                         # (F, 2M-1, 2M-1), centre at M-1
n = full.shape[-1]
x = (np.arange(n) - (n - 1) / 2) * h
X, Y = np.meshgrid(x, x)
r = np.hypot(X, Y)
ap = r <= R
pad = 2 * n
kx = 2 * np.pi * np.fft.fftfreq(pad, h)
KX, KY = np.meshgrid(kx, kx)
xs = (np.arange(pad) - pad // 2) * h
XS, YS = np.meshgrid(xs, xs)
rs = np.hypot(XS, YS)
out = dict(lam_nm=[], eff=[], eff_ideal=[], transmitted=[])
for i, L in enumerate(lam):
    k = 2 * np.pi / L
    kz = np.sqrt((k ** 2 - KX ** 2 - KY ** 2).astype(complex))
    res = []
    for E in (full[i] * ap, np.exp(-1j * k * (np.sqrt(r ** 2 + f ** 2) - f)) * ap):
        P = np.zeros((pad, pad), complex)
        o = (pad - n) // 2
        P[o:o + n, o:o + n] = E
        F = np.fft.fft2(np.fft.ifftshift(P)) * np.exp(1j * kz * zprop) * (np.imag(kz) == 0)
        I = np.abs(np.fft.fftshift(np.fft.ifft2(F))) ** 2
        res.append(I[rs <= 3 * 0.61 * L / NA].sum() / ap.sum())
    out["lam_nm"].append(round(L * 1e3))
    out["eff"].append(float(res[0]))
    out["eff_ideal"].append(float(res[1]))
    out["transmitted"].append(float((np.abs(full[i]) ** 2 * ap).sum() / ap.sum()))
e, ei = np.array(out["eff"]), np.array(out["eff_ideal"])
print(f"{D.name} ({dx} nm{suf}): NA {NA:.2f}  focusing efficiency mean {e.mean():.3f} min {e.min():.3f} "
      f"({out['lam_nm'][int(e.argmin())]} nm) max {e.max():.3f} | ideal lens {ei.mean():.3f} | "
      f"transmitted through the aperture {np.mean(out['transmitted']):.3f}")
for j in range(0, len(e), 10):
    print(f"   {out['lam_nm'][j]} nm: {e[j]:.3f} (ideal {ei[j]:.3f})")
json.dump(out, open(D / f"focal_efficiency_{dx}nm{suf}.json", "w"), indent=1)
