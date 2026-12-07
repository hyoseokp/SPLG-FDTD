"""Vector check of the scalar lens metrics of lens_metrics.py, from exit_quarter_<dx>nm.npz with Ex and Ey (verify_lens_d4
--save-ey). The tangential exit field inside the aperture is propagated plane wave by plane wave, Ez and H follow from
the transversality and from Faraday's law, and the power is the flux of the Poynting vector through a plane: focal-plane
flux within radius 1.5 lambda / NA over the flux incident on the aperture from the silica (n_SiO2 |E_inc|^2 per area).
Also reported: the flux through the exit plane (transmission of the aperture), the fraction of the focal-spot power in the
Ey and Ez intensities, and the scalar (Ex only) efficiency for comparison.
usage: python vector_efficiency.py DESIGN_DIR [dx_nm=20]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

D = Path(sys.argv[1])
dx = int(sys.argv[2]) if len(sys.argv) > 2 else 20
a = json.load(open(D / "history.json"))["args"]
z = np.load(D / f"exit_quarter_{dx}nm.npz")
lam = z["lam_nm"].astype(float) * 1e-3
h = dx * 1e-3
R, f = a["diam_um"] / 2, a["focal_um"]
NA = R / np.hypot(R, f)
zf = f - 0.48
NS = 1.444
dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2e9 else "cpu"
Nq = z["Ex"].shape[-1] - 1
# Ex at (i + 1/2, j), even in x and y; Ey at (i, j + 1/2), odd in x and y (d4_yee)
Ex = z["Ex"]
Ey = z["Ey"]
fx = np.concatenate([Ex[:, :, Nq - 1::-1], Ex[:, :, :Nq]], 2)
fx = np.concatenate([fx[:, Nq:0:-1], fx[:, :Nq]], 1)
fy = np.concatenate([-Ey[:, :, Nq:0:-1], Ey[:, :, :Nq]], 2)
fy = np.concatenate([-fy[:, Nq - 1::-1], fy[:, :Nq]], 1)
n = 2 * Nq
xh, xn = (np.arange(n) - Nq + 0.5) * h, (np.arange(n) - Nq) * h
apx = torch.tensor(np.hypot(*np.meshgrid(xh, xn)) <= R, device=dev)
apy = torch.tensor(np.hypot(*np.meshgrid(xn, xh)) <= R, device=dev)
pad, o = 2 * n, n // 2
k1 = 2 * np.pi * np.fft.fftfreq(pad, h)
kx, ky = torch.tensor(k1[None, :], device=dev, dtype=torch.float64), torch.tensor(k1[:, None], device=dev, dtype=torch.float64)
sx, sy = torch.exp(-0.5j * kx * h).to(torch.complex64), torch.exp(-0.5j * ky * h).to(torch.complex64)
xs = (np.arange(pad) - pad // 2) * h
rs = torch.tensor(np.hypot(*np.meshgrid(xs, xs)), device=dev, dtype=torch.float32)
out = dict(lam_nm=[round(v * 1e3) for v in lam], efficiency=[], scalar=[], exit_flux=[], ey_fraction=[], ez_fraction=[])
area = float(np.pi * R ** 2 / h ** 2)


def spec(E, ap, shift):
    P = torch.zeros((pad, pad), dtype=torch.complex64, device=dev)
    P[o:o + n, o:o + n] = torch.tensor(E, device=dev) * ap
    return torch.fft.fft2(torch.fft.ifftshift(P)) * shift


for i, L in enumerate(lam):
    k = 2 * np.pi / L
    Ax, Ay = spec(fx[i], apx, sx), spec(fy[i], apy, sy)
    kz2 = k ** 2 - kx ** 2 - ky ** 2
    keep = kz2 > 0
    kz = torch.sqrt(kz2.clamp_min(1e-12))
    Az = -(kx * Ax + ky * Ay) / kz * keep
    Hx, Hy = (ky * Az - kz * Ay) / k, (kz * Ax - kx * Az) / k                # H in units of E / Z0
    ifft = lambda A, dz: torch.fft.fftshift(torch.fft.ifft2(A * torch.exp(1j * kz * dz).to(torch.complex64) * keep))
    Sz = lambda ex, ey, hx, hy: (ex * hy.conj() - ey * hx.conj()).real
    fl = Sz(*[ifft(A, zf) for A in (Ax, Ay, Hx, Hy)])
    e0 = Sz(*[ifft(A, 0.0) for A in (Ax, Ay, Hx, Hy)])
    disk = rs <= 1.5 * L / NA
    inc = NS * area                                                           # flux incident from the silica, |E_inc| = 1
    out["efficiency"].append(float(fl[disk].sum() / inc))
    out["exit_flux"].append(float(e0.sum() / inc))
    ex, ey, ez = ifft(Ax, zf), ifft(Ay, zf), ifft(Az, zf)
    tot = (ex.abs() ** 2 + ey.abs() ** 2 + ez.abs() ** 2)[disk].sum()
    out["ey_fraction"].append(float((ey.abs() ** 2)[disk].sum() / tot))
    out["ez_fraction"].append(float((ez.abs() ** 2)[disk].sum() / tot))
    out["scalar"].append(float((ex.abs() ** 2)[disk].sum() / inc))
A = lambda k_: float(np.mean(out[k_]))
print(f"{D.name}: vector efficiency {A('efficiency'):.3f} (min {min(out['efficiency']):.3f}), scalar Ex {A('scalar'):.3f}, aperture flux {A('exit_flux'):.3f}, "
      f"focal Ey {A('ey_fraction'):.3f} Ez {A('ez_fraction'):.3f}", flush=True)
json.dump(out, open(D / f"vector_efficiency_{dx}nm.json", "w"), indent=1)
