"""Group delay delivered by the SiN stack of a D4 lens design, at the top of the stack.

The normalized exit field (verify_lens_d4: exit_quarter_<dx>nm.npz, quarter Ex / e_inc in the air 480 nm above the
SiO2 cladding) is mirror-unfolded, zero-padded and propagated back through the uniform air gap and the cladding to the
top of the SiN stack (angular spectrum, propagating waves only; amplitude of the interface transmission ignored, so the
phase and hence the delay are exact for each plane wave). Per cell, the unwrapped phase is fitted linearly in omega over
the band (|E| weights) after averaging the complex field over 0.3 um pupil cells, by a quadratic polynomial in omega
whose linear coefficient at the band centre is the group delay (as in the voxel-lens paper); L(r) = c [tau(0) - tau(r)]
is azimuthally averaged with |E|^2 weights, and the power within +-0.28 um of the requirement ((pi/2) / (k_420 - k_670))
is reported per ring. The requirement is that
of an ideal lens: a unit-amplitude wave converging on the focus (f above the cladding top) at the exit plane, propagated
back the same way, so both refer to the same plane. Its delay is frequency independent (non-dispersive air and SiO2) and
is taken by a centred difference at the band centre; the measured delay is that of the ideal plus the fitted delay of
E / E_ideal, whose phase changes slowly with frequency (an unwrap of the absolute phase fails for large lenses). The single-pass bound is H times the
band-averaged group-index contrast of SiN (Sellmeier) and the model's SiO2.
Only differences of delay across the pupil matter for the focus, so the residual delivered - required is also scored with a
free common offset: in_tolerance_free is the largest power fraction inside any window of width 2 tol, residual_rms_um the
power-weighted rms residual about its mean. in_tolerance_total keeps the delays referred to the centre (r < 1 um).
usage: python group_delay.py DESIGN_DIR [dx_nm=20] [suffix]"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
dx = int(sys.argv[2]) if len(sys.argv) > 2 else 20
suf = sys.argv[3] if len(sys.argv) > 3 else ""
a = json.load(open(D / "history.json"))["args"]
z = np.load(D / f"exit_quarter_{dx}nm{suf}.npz")
Eq, lam = z["Ex"], z["lam_nm"].astype(float) * 1e-3                    # (F, M, M), um
h = dx * 1e-3
R, f, H = a["diam_um"] / 2, a["focal_um"], a["H"] * 1e-3
GAP, CLAD, N_SIO2 = 0.48, 0.6, 1.444                                     # um; the model's SiO2 is non-dispersive
c = 0.299792458                                                          # um / fs
w = 2 * np.pi * c / lam                                                  # rad / fs


def n_sin(L):
    L2 = L ** 2
    return np.sqrt(1 + 3.0249 * L2 / (L2 - 0.1353406 ** 2) + 40314 * L2 / (L2 - 1239.842 ** 2))


lo, hi = lam.max(), lam.min()
ng_sin = (n_sin(hi) / hi - n_sin(lo) / lo) / (1 / hi - 1 / lo)          # band average of d(n w)/dw
bound = H * (ng_sin - N_SIO2)

Nq = Eq.shape[-1] - 1                                                    # Ex at x = (i + 1/2) h, y = j h from the axis
full = np.concatenate([Eq[:, :, Nq - 1::-1], Eq[:, :, :Nq]], 2)
full = np.concatenate([full[:, Nq:0:-1], full[:, :Nq]], 1)               # (F, 2 Nq, 2 Nq), rows j = -Nq .. Nq - 1
n = full.shape[-1]
x, y = (np.arange(n) - Nq + 0.5) * h, (np.arange(n) - Nq) * h
r2 = np.add.outer(y ** 2, x ** 2)
fe = f - GAP                                                             # focus seen from the exit plane
pad = 2 * n
o = (pad - n) // 2
kx = 2 * np.pi * np.fft.fftfreq(pad, h)
KK = np.add.outer(kx ** 2, kx ** 2)


def back(E, L):
    """Exit plane -> top of the stack (air gap, then cladding), propagating plane waves only."""
    k = 2 * np.pi / L
    P = np.zeros((pad, pad), complex)
    P[o:o + n, o:o + n] = E
    kza = np.sqrt((k ** 2 - KK).astype(complex))
    kzs = np.sqrt(((N_SIO2 * k) ** 2 - KK).astype(complex))
    prop = (KK < k ** 2) * np.exp(-1j * (kza.real * GAP + kzs.real * CLAD))
    return np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(P)) * prop)          # DFT convention: forward ~ exp(+i kz z)


def cells(x, cs):
    """Average (F, pad, pad) over cs x cs pixel cells (cell grid centred on the axis)."""
    m = (x.shape[-1] // 2) % cs
    y = x[..., m:m + (x.shape[-1] - m) // cs * cs, m:m + (x.shape[-1] - m) // cs * cs]
    n_ = y.shape[-1] // cs
    return y.reshape(*y.shape[:-2], n_, cs, n_, cs).mean((-1, -3))


def delay(stack):
    """Group delay (fs) at the band centre and the mean power per cell, from (F, nc, nc) complex fields: weighted
    quadratic fit of the unwrapped phase in omega."""
    ph = np.unwrap(np.angle(stack), axis=0)
    A = np.abs(stack)
    W = A / A.max(0, keepdims=True).clip(1e-30)
    t = (w - w.mean()) / (w.max() - w.min())
    V = np.stack([np.ones_like(t), t, t ** 2], 1)                        # (F, 3)
    G = np.einsum("fi,fj,fyx->yxij", V, V, W)
    b = np.einsum("fi,fyx->yxi", V, W * ph)
    coef = np.linalg.solve(G + 1e-12 * np.eye(3), b[..., None])[..., 0]
    return coef[..., 1] / (w.max() - w.min()), (A ** 2).mean(0)


mask = np.sqrt(r2) <= R * fe / f + 2 * h                                 # the converging ideal beam at the exit plane
ideal_of = lambda L: np.fft.fftshift(back(np.exp(-2j * np.pi / L * np.sqrt(r2 + fe ** 2)) * mask, L))
CS = max(int(round(0.3 / h)), 1)                                          # pupil cell (pixels)
rel = []
for i, L in enumerate(lam):
    Bi = ideal_of(L)
    rel.append(cells(np.fft.fftshift(back(full[i], L)) * np.conj(Bi) / np.abs(Bi).clip(1e-3 * np.abs(Bi).max()), CS))
tau_rel, P = delay(np.array(rel))
Lc, dL = 2 * np.pi * c / w.mean(), 1e-3                                  # centred difference at the band centre
Bp, Bm = ideal_of(Lc * (1 - dL)), ideal_of(Lc * (1 + dL))
tau_ideal = cells(np.angle(Bp * np.conj(Bm))[None] / (w.mean() * 2 * dL), CS)[0]
nc = tau_rel.shape[-1]
xc = (np.arange(nc) - (nc - 1) / 2) * CS * h
rs = np.sqrt(np.add.outer(xc ** 2, xc ** 2))
TOL = (np.pi / 2) / (2 * np.pi / lam.min() - 2 * np.pi / lam.max())
out = {"cell_um": CS * h, "tol_um": float(TOL)}
edges = np.linspace(0, R, 11)
out["r"] = [float(0.5 * (edges[j] + edges[j + 1])) for j in range(10)]
c0 = rs < 1.0
ring = [(rs >= edges[j]) & (rs < edges[j + 1]) for j in range(10)]
Ls = {}
for name, tau in (("delivered", tau_ideal + tau_rel), ("required", tau_ideal)):
    Ls[name] = c * ((tau * P)[c0].sum() / P[c0].sum() - tau)
    out[name] = [float((Ls[name] * P)[g].sum() / max(P[g].sum(), 1e-30)) for g in ring]
inside = np.abs(Ls["delivered"] - Ls["required"]) < TOL
out["in_tolerance"] = [float(P[g & inside].sum() / max(P[g].sum(), 1e-30)) for g in ring]
ap = rs <= R
out["in_tolerance_total"] = float(P[ap & inside].sum() / P[ap].sum())
res, Pa = (Ls["delivered"] - Ls["required"])[ap], P[ap]
order = np.argsort(res)
res_s, cum = res[order], np.concatenate([[0], np.cumsum(Pa[order])])
hi = np.searchsorted(res_s, res_s + 2 * TOL, side="right")
win = cum[hi] - cum[np.arange(len(res_s))]
j = int(np.argmax(win))
offset = res_s[j] + TOL
mean = (res * Pa).sum() / Pa.sum()
insidef = np.abs(Ls["delivered"] - Ls["required"] - offset) < TOL
out["in_tolerance_free"] = float(win[j] / cum[-1])
out["free_offset_um"] = float(offset)
out["residual_rms_um"] = float(np.sqrt((((res - mean) ** 2) * Pa).sum() / Pa.sum()))
out["in_tolerance_free_ring"] = [float(P[g & insidef].sum() / max(P[g].sum(), 1e-30)) for g in ring]
out["ring_power"] = [float(P[g].sum() / P[ap].sum()) for g in ring]
out["bound"] = float(bound)
print(f"{D.name}: D {a['diam_um']} um, f {f} um, H {H} um, {a['layers']} layers | at the top of the stack: "
      f"required at the rim {out['required'][-1]:.2f} um, single-pass bound {bound:.2f} um (dn_g {ng_sin - N_SIO2:.3f}), "
      f"power within +-{TOL:.2f} um: {out['in_tolerance_total']:.2f}, with a free offset {out['in_tolerance_free']:.2f} "
      f"(offset {offset:+.2f} um), rms residual {out['residual_rms_um']:.2f} um")
for j in range(10):
    print(f"  r {out['r'][j]:5.2f} um  delivered {out['delivered'][j]:6.2f}  required {out['required'][j]:6.2f}"
          f"  (in tolerance {out['in_tolerance'][j]:.2f})")
json.dump(out, open(D / f"group_delay_{dx}nm{suf}.json", "w"), indent=1)
