"""Focal fields of a D4 lens design for the figures, from exit_quarter_<dx>nm.npz: intensity in the x-z plane through the
axis and in the focal plane at chosen wavelengths (angular spectrum of the aperture field, as lens_metrics.py), normalized
by the focal intensity of the ideal lossless lens at that wavelength. Output: DESIGN_DIR/focus_maps_<dx>nm.npz, or focus_maps_<dx>nm_wide.npz
if the half width of the maps is given.
usage: python focus_maps.py DESIGN_DIR [dx_nm=20] [lam_nm=450,550,650] [half_width_um=2.5]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

D = Path(sys.argv[1])
dx = int(sys.argv[2]) if len(sys.argv) > 2 else 20
want = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [450.0, 550.0, 650.0]
a = json.load(open(D / "history.json"))["args"]
z = np.load(D / f"exit_quarter_{dx}nm.npz")
Eq, lam = z["Ex"], z["lam_nm"].astype(float)
h = dx * 1e-3
R, f = a["diam_um"] / 2, a["focal_um"]
NA = R / np.hypot(R, f)
GAP = 0.48
zf = f - GAP
dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2e9 else "cpu"
Nq = Eq.shape[-1] - 1
x_, y_ = (np.arange(2 * Nq) - Nq + 0.5) * h, (np.arange(2 * Nq) - Nq) * h
r = np.hypot(*np.meshgrid(x_, y_))
ap = torch.tensor(r <= R, device=dev)
rt = torch.tensor(r, device=dev, dtype=torch.float64)
n, pad = 2 * Nq, 4 * Nq
o = n // 2
kx = 2 * np.pi * np.fft.fftfreq(pad, h)
KK = torch.tensor(np.add.outer(kx ** 2, kx ** 2), device=dev, dtype=torch.float64)
shift = torch.tensor(np.exp(-1j * kx * h / 2), device=dev, dtype=torch.complex64)
c0 = pad // 2
half = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5
name = f"focus_maps_{dx}nm" + ("_wide" if len(sys.argv) > 4 else "") + ".npz"
xw, zw = int(round(half / h)), 21
zs = np.linspace(GAP + 0.1, 2 * f, 121) - GAP                              # from the exit plane
ax_ = (np.arange(-xw, xw + 1)) * h
res = dict(lam_nm=[], x=ax_, z=zs + GAP, NA=NA, f=f, D=a["diam_um"], H=a["H"], layers=a["layers"])
XZ, XY = [], []
for L0 in want:
    i = int(np.argmin(np.abs(lam - L0)))
    L = lam[i] * 1e-3
    k = 2 * np.pi / L
    kz2 = k ** 2 - KK
    kz = torch.sqrt(kz2.clamp_min(0))

    def spec(E):
        P = torch.zeros((pad, pad), dtype=torch.complex64, device=dev)
        P[o:o + n, o:o + n] = (E * ap).to(torch.complex64)
        return torch.fft.fft2(torch.fft.ifftshift(P)) * shift

    def go(F_, dz):
        return torch.fft.fftshift(torch.fft.ifft2(F_ * torch.exp(1j * kz * dz).to(torch.complex64) * (kz2 > 0)))

    Fk = spec(torch.tensor(np.concatenate([np.concatenate([Eq[i, :, Nq - 1::-1], Eq[i, :, :Nq]], 1)[Nq:0:-1],
                                           np.concatenate([Eq[i, :, Nq - 1::-1], Eq[i, :, :Nq]], 1)[:Nq]], 0), device=dev))
    Fi = spec(torch.exp(-1j * k * (torch.sqrt(rt ** 2 + zf ** 2) - zf)))
    I0 = float(go(Fi, zf)[c0, c0].abs() ** 2)
    XZ.append(np.stack([(go(Fk, float(dz))[c0, c0 - xw:c0 + xw + 1].abs() ** 2 / 1.444 / I0).cpu().numpy() for dz in zs]))
    XY.append((go(Fk, zf)[c0 - xw:c0 + xw + 1, c0 - xw:c0 + xw + 1].abs() ** 2 / 1.444 / I0).cpu().numpy())
    res["lam_nm"].append(float(lam[i]))
np.savez_compressed(D / name, XZ=np.array(XZ), XY=np.array(XY), **{k: np.array(v) for k, v in res.items()})
print("saved", D / name, [round(float(v[np.unravel_index(v.argmax(), v.shape)]), 3) for v in XY])
