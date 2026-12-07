"""Lens figure of merit on a common footing for any grid. The exact exit-plane Fourier orders give the band-limited
tangential field on the exit plane; inside the lens aperture (a disk of the design diameter) it is propagated to
the focal point by the Rayleigh-Sommerfeld integral of the first kind, as for an isolated lens, so that light of
the periodic images of the simulation domain cannot reach the focus. The intensity is normalized by an ideal
lossless lens of the same aperture (all incident power from the silica substrate leaves the pupil into air,
amplitude sqrt(n_sub), ideal focusing phase), evaluated with the same integral."""
from __future__ import annotations

import functools
import math

import numpy as np
import torch

import common as cm


def kvec(n, L_um, device):
    m = torch.fft.fftfreq(n, 1.0 / n, device=device)
    return 2 * math.pi * m / L_um


def orders(E, dx_um, L_um):
    """E (..., 2, n, n) exit-plane DFT on a Yee grid (Ex at ((i+1/2), j), Ey at (i, (j+1/2)) cells, index [y, x])
    -> exact Fourier coefficients (..., 2, n, n) of the period L_um (independent of common.PERIOD_NM)."""
    n = E.shape[-1]
    k = kvec(n, L_um, E.device)
    kx, ky = k[None, :], k[:, None]
    c = torch.fft.fft2(E) / n ** 2
    sx = torch.stack([torch.exp(-1j * kx * 0.5 * dx_um) * torch.ones_like(ky),
                      torch.exp(-1j * ky * 0.5 * dx_um) * torch.ones_like(kx)], 0)
    return c * sx.to(c.dtype)


def rs_kernel(n, L_um, lam_um, dz_um, R_um, device, dtype=torch.complex64):
    """Weights w (n, n) such that sum(u * w) is the Rayleigh-Sommerfeld field on the axis of the domain centre at
    distance dz_um from a field u sampled at the cell centres ((j+1/2) L/n), restricted to the disk of radius R_um."""
    h = L_um / n
    x = (torch.arange(n, device=device, dtype=torch.float64) + 0.5) * h - L_um / 2
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    r = torch.sqrt(r2 + dz_um ** 2)
    k = 2 * math.pi / lam_um
    K = (dz_um / r) * (1 / r - 1j * k) * torch.exp(1j * k * r) / r / (2 * math.pi) * h * h
    return (K * (r2 <= R_um ** 2)).to(dtype)


def pupil_field(c, L_um, lam_um, up_um=0.0):
    """c (..., n, n) coefficients of one component -> propagating part sampled at the cell centres, after up_um of air."""
    n = c.shape[-1]
    k = kvec(n, L_um, c.device)
    kx, ky = k[None, :], k[:, None]
    kz2 = (2 * math.pi / lam_um) ** 2 - kx ** 2 - ky ** 2
    keep = kz2 > 0
    sh = torch.exp(1j * ((kx + ky) * (0.5 * L_um / n) + torch.sqrt(kz2.clamp_min(0)) * up_um)).to(c.dtype)
    return torch.fft.ifft2(torch.where(keep, c * sh, torch.zeros_like(c))) * n ** 2


PUPIL_GAP_UM = None       # height of the pupil plane above the layer top; None: the exit monitor


def monitor_gap():
    return (cm.MON_Z_NM - cm.LAYER_NM) * 1e-3


def focal_dz(focal_um):
    return focal_um - (monitor_gap() if PUPIL_GAP_UM is None else PUPIL_GAP_UM)   # focal length is measured from the layer top


@functools.lru_cache(maxsize=64)
def ideal_intensity(diam_um, focal_um, lam_um, h_um=0.02, device="cpu"):
    """Focal intensity of the ideal lossless lens, sampled finely enough to be grid independent."""
    R, dz = diam_um / 2, focal_dz(focal_um)
    n = int(math.ceil(diam_um / h_um))
    L = n * h_um
    x = (torch.arange(n, device=device, dtype=torch.float64) + 0.5) * h_um - L / 2
    r = torch.hypot(x[None, :], x[:, None])
    k = 2 * math.pi / lam_um
    u = math.sqrt(cm.N_SIO2) * torch.exp(-1j * k * (torch.sqrt(r ** 2 + dz ** 2) - dz))
    w = rs_kernel(n, L, lam_um, dz, R, device, torch.complex128)
    return float((u * w).sum().abs() ** 2)


def fom_from_orders(c, e_inc, lam_idx, diam_um, focal_um, L_um):
    """Focal figure of merit (len(lam_idx),) from exact coefficients c (F, 2, n, n) of the exit plane (Ex input),
    normalized by the incident field e_inc (F,). Differentiable in c."""
    dz = focal_dz(focal_um)
    up = 0.0 if PUPIL_GAP_UM is None else PUPIL_GAP_UM - monitor_gap()   # the orders are carried from the monitor to the pupil plane
    out = []
    for l in lam_idx:
        lam = cm.LAMBDAS_NM[l] * 1e-3
        u = pupil_field(c[l, 0] / e_inc[l], L_um, lam, up)
        w = rs_kernel(c.shape[-1], L_um, lam, dz, diam_um / 2, c.device, u.dtype)
        out.append((u * w).sum().abs() ** 2 / ideal_intensity(diam_um, focal_um, lam))
    return torch.stack(out)


def lens_fom_native(E, dx_nm, e_inc, lam_idx, diam_um, focal_um, L_um):
    """E (F, 2, n, n) exit-plane DFT on a Yee grid of spacing dx_nm -> (len(lam_idx),) relative focal intensity."""
    return fom_from_orders(orders(E, dx_nm * 1e-3, L_um), e_inc, lam_idx, diam_um, focal_um, L_um)
