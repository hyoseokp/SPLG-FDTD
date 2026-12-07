"""Optical metrics of a D4 lens design from its normalized exit field (verify_lens_d4: exit_quarter_<dx>nm.npz, Ex / e_inc
in the air 480 nm above the device). The field inside the aperture (r <= D / 2) is mirror-unfolded, zero-padded (isolated
lens) and propagated by the angular spectrum (propagating waves only). Per wavelength:
  focal_ratio      focal intensity relative to an ideal lossless lens of the same aperture (the design objective; the
                   exit field is normalized by the field incident in silica, so a lossless pupil has |E|^2 = n_SiO2)
  efficiency       power within radius 1.5 lambda / NA (3 diffraction-limited FWHM) of the axis in the focal plane / power
                   incident on the aperture from the silica (scalar: |Ex|^2, normalized by n_SiO2)
  eff_ideal        the same for the ideal lossless lens
  fwhm_x, fwhm_y   full widths at half maximum of the focal spot through the axis (um)
  z_peak           axial position of the intensity maximum, from the device top (um), and the depth of focus lambda / NA^2
  chromatic        focal_ratio of the same aperture with an uncorrected (phase-only) lens designed at the band centre:
                   no group-delay correction at all, phase(r, lam) = phi_ideal(r, lam0) lam0 / lam
usage: python lens_metrics.py DESIGN_DIR [dx_nm=20] [suffix]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

D = Path(sys.argv[1])
dx = int(sys.argv[2]) if len(sys.argv) > 2 else 20
suf = sys.argv[3] if len(sys.argv) > 3 else ""
a = json.load(open(D / "history.json"))["args"]
z = np.load(D / f"exit_quarter_{dx}nm{suf}.npz")
Eq, lam = z["Ex"], z["lam_nm"].astype(float) * 1e-3
h = dx * 1e-3
R, f = a["diam_um"] / 2, a["focal_um"]
NA = R / np.hypot(R, f)
GAP = 0.48
zf = f - GAP
dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2e9 else "cpu"
cdtype = torch.complex64

# Ex lies at x = (i + 1/2) h, y = j h from the axis: even mirror images on the half-staggered x and node y samples
Nq = Eq.shape[-1] - 1
full = np.concatenate([Eq[:, :, Nq - 1::-1], Eq[:, :, :Nq]], 2)
full = np.concatenate([full[:, Nq:0:-1], full[:, :Nq]], 1)               # (F, 2 Nq, 2 Nq), rows j = -Nq .. Nq - 1
n = full.shape[-1]
x, y = (np.arange(n) - Nq + 0.5) * h, (np.arange(n) - Nq) * h
r = np.hypot(*np.meshgrid(x, y))
ap = r <= R
pad = 2 * n
o = (pad - n) // 2
kx = 2 * np.pi * np.fft.fftfreq(pad, h)
KK = torch.tensor(np.add.outer(kx ** 2, kx ** 2), device=dev, dtype=torch.float64)
shift_x = torch.tensor(np.exp(-1j * kx * h / 2), device=dev, dtype=cdtype)    # samples at x -> nodes of the output grid
xs = (np.arange(pad) - pad // 2) * h
rs = torch.tensor(np.hypot(*np.meshgrid(xs, xs)), device=dev, dtype=torch.float32)
c0 = pad // 2
apt = torch.tensor(ap, device=dev)
rt = torch.tensor(r, device=dev, dtype=torch.float64)
zax = np.linspace(max(zf - 3.0 * np.max(lam) / NA ** 2, 0.2), zf + 3.0 * np.max(lam) / NA ** 2, 61)
AMP2 = 1.444                                                               # |E|^2 of a lossless pupil, incident field 1 in silica


def spectrum(E):
    P = torch.zeros((pad, pad), dtype=cdtype, device=dev)
    P[o:o + n, o:o + n] = (E * apt).to(cdtype)
    return torch.fft.fft2(torch.fft.ifftshift(P)) * shift_x


def focal(Fk, k, dz):
    kz2 = k ** 2 - KK
    prop = torch.exp(1j * torch.sqrt(kz2.clamp_min(0)) * dz).to(cdtype) * (kz2 > 0)
    return torch.fft.fftshift(torch.fft.ifft2(Fk * prop))


def fwhm(I):
    """Full width at half maximum of a 1D profile (centre at c0), linear interpolation of the half-maximum crossings."""
    p = I / I[c0]
    def side(s):
        j = c0
        while 0 < j + s < len(p) - 1 and p[j + s] > 0.5:
            j += s
        return abs(j - c0) + (p[j] - 0.5) / max(p[j] - p[j + s], 1e-12)
    return float((side(1) + side(-1)) * h)


ph = lambda kk, zz: torch.exp(-1j * kk * (torch.sqrt(rt ** 2 + zz ** 2) - zz))
fa = torch.tensor(full, device=dev)
keys = ("focal_ratio", "efficiency", "eff_ideal", "fwhm_x", "fwhm_y", "z_peak", "chromatic", "strehl")
out = {k: [] for k in keys}
out["lam_nm"] = [round(v * 1e3) for v in lam]
pow_ap = float(apt.sum())
L0 = 2 / (1 / lam.min() + 1 / lam.max())                                  # centre of the band in frequency
for i, L in enumerate(lam):
    k = 2 * np.pi / L
    Fk, Fi = spectrum(fa[i]), spectrum(ph(k, torch.tensor(zf, device=dev)))
    Ef, Ei = focal(Fk, k, zf), focal(Fi, k, zf)
    I, Ii = Ef.abs() ** 2 / AMP2, Ei.abs() ** 2
    disk = rs <= 1.5 * L / NA
    out["focal_ratio"].append(float(I[c0, c0] / Ii[c0, c0]))
    out["efficiency"].append(float(I[disk].sum() / pow_ap))
    out["eff_ideal"].append(float(Ii[disk].sum() / pow_ap))
    out["strehl"].append(float((I[c0, c0] / I[disk].sum()) / (Ii[c0, c0] / Ii[disk].sum())))
    Ic = I.cpu().numpy()
    out["fwhm_x"].append(fwhm(Ic[c0]))
    out["fwhm_y"].append(fwhm(Ic[:, c0]))
    ax = [float(focal(Fk, k, dz)[c0, c0].abs() ** 2) for dz in zax]
    j = int(np.argmax(ax))
    if 0 < j < len(zax) - 1:
        d = 0.5 * (ax[j - 1] - ax[j + 1]) / (ax[j - 1] - 2 * ax[j] + ax[j + 1])
    else:
        d = 0.0
    out["z_peak"].append(float(zax[j] + d * (zax[1] - zax[0]) + GAP))
    Fc = spectrum(ph(2 * np.pi / L0, torch.tensor(zf, device=dev)) ** 1)                 # same phase at every wavelength
    out["chromatic"].append(float(focal(Fc, k, zf)[c0, c0].abs() ** 2 / Ii[c0, c0]))
lamn = lam * 1e3
A = np.array
res = dict(out, NA=float(NA), diam_um=a["diam_um"], focal_um=f, H=a["H"], layers=a["layers"], dx_nm=dx,
           dof_um=(lam / NA ** 2).tolist(), fwhm_limit_um=(lam / (2 * NA)).tolist(),
           summary=dict(focal_ratio_mean=float(A(out["focal_ratio"]).mean()), focal_ratio_min=float(A(out["focal_ratio"]).min()),
                        efficiency_mean=float(A(out["efficiency"]).mean()), efficiency_min=float(A(out["efficiency"]).min()),
                        eff_ideal_mean=float(A(out["eff_ideal"]).mean()),
                        fwhm_over_limit_mean=float(np.mean((A(out["fwhm_x"]) + A(out["fwhm_y"])) / 2 / (lam / (2 * NA)))),
                        fwhm_over_limit_max=float(np.max((A(out["fwhm_x"]) + A(out["fwhm_y"])) / 2 / (lam / (2 * NA)))),
                        focal_shift_um_max=float(np.max(np.abs(A(out["z_peak"]) - f))),
                        focal_shift_dof_max=float(np.max(np.abs(A(out["z_peak"]) - f) / (lam / NA ** 2))),
                        chromatic_mean=float(A(out["chromatic"]).mean()), chromatic_min=float(A(out["chromatic"]).min()),
                        strehl_mean=float(A(out["strehl"]).mean())))
json.dump(res, open(D / f"lens_metrics_{dx}nm{suf}.json", "w"), indent=1)
s = res["summary"]
print(f"{D.name} ({dx} nm{suf}) NA {NA:.2f}: ratio {s['focal_ratio_mean']:.3f} (min {s['focal_ratio_min']:.3f}) | efficiency {s['efficiency_mean']:.3f} "
      f"(min {s['efficiency_min']:.3f}, ideal {s['eff_ideal_mean']:.3f}) | FWHM/limit {s['fwhm_over_limit_mean']:.2f} (max {s['fwhm_over_limit_max']:.2f}) "
      f"| focal shift max {s['focal_shift_um_max']:.2f} um = {s['focal_shift_dof_max']:.2f} DOF | uncorrected lens {s['chromatic_mean']:.3f} "
      f"(min {s['chromatic_min']:.3f}) | Strehl {s['strehl_mean']:.2f}", flush=True)
