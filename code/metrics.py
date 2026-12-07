"""Exit-plane diffraction orders on a common footing for every grid.

Both solvers sample a band-limited periodic field; its Fourier coefficients are recovered exactly by
correcting the sample positions (staggered Yee or quadrature-centre points) and, for TorchFDTD's
quadrature points, the midpoint linear interpolation (factor cos(k h/2) along the interpolated axis)."""
from __future__ import annotations

import numpy as np
import torch

import common as cm


def kgrid(n, period_nm):
    m = np.fft.fftfreq(n, 1.0 / n)                            # integer order index
    return m, 2 * np.pi * m / period_nm


def orders_native(E, dx_nm):
    """E (..., 2, N, N) complex: Ex at ((i+1/2), j), Ey at (i, (j+1/2)) in cells -> coefficients (..., 2, N, N)."""
    n = E.shape[-1]
    _, k = kgrid(n, cm.PERIOD_NM)
    kx = torch.as_tensor(k, device=E.device)[None, :]
    ky = torch.as_tensor(k, device=E.device)[:, None]
    c = torch.fft.fft2(E) / n ** 2
    sx = torch.stack([torch.exp(-1j * kx * 0.5 * dx_nm) * torch.ones_like(ky),          # Ex x-offset 1/2
                      torch.exp(-1j * ky * 0.5 * dx_nm) * torch.ones_like(kx)], 0)      # Ey y-offset 1/2
    return c * sx.to(c.dtype)


def orders_tfd(fields, nq, dx_nm):
    """TorchFDTD monitor fields (F, nq*nq, comps) at quadrature centres ((i+1/2), (j+1/2)) * period/nq,
    points ordered x-major (meshgrid 'ij'); comps 0, 1 = Ex, Ey. Returns (F, 2, nq, nq) [y, x] coefficients."""
    F = fields.shape[0]
    E = torch.as_tensor(fields[:, :, :2]).reshape(F, nq, nq, 2).permute(0, 3, 2, 1)   # (F, 2, y, x)
    _, k = kgrid(nq, cm.PERIOD_NM)
    kx = torch.as_tensor(k)[None, :]
    ky = torch.as_tensor(k)[:, None]
    h = cm.PERIOD_NM / nq
    c = torch.fft.fft2(E) / nq ** 2
    shift = torch.exp(-1j * (kx + ky) * 0.5 * h)                      # sample positions (i+1/2) h
    # Ex native x = (i+1/2) dx: interpolated along y only; Ey along x only (exact midpoints when h = dx)
    interp = torch.stack([torch.cos(ky * dx_nm / 2) * torch.ones_like(kx), torch.cos(kx * dx_nm / 2) * torch.ones_like(ky)], 0)
    return c * shift / interp


def propagating_mask(n, lam_nm):
    """(F, N, N) mask of orders propagating in air."""
    _, k = kgrid(n, cm.PERIOD_NM)
    kt = np.sqrt(k[None, :] ** 2 + k[:, None] ** 2)
    return np.stack([kt < 2 * np.pi / l * 0.999 for l in lam_nm])


def crop_orders(c, n_keep):
    """Keep the orders representable on an n_keep grid (centred), for cross-grid comparison."""
    n = c.shape[-1]
    idx = np.r_[0:(n_keep + 1) // 2, n - n_keep // 2:n]
    return c[..., idx, :][..., :, idx]


def rel_error(c_test, c_ref, mask):
    """Relative L2 error over propagating orders, per (batch..., F)."""
    m = torch.as_tensor(mask, device=c_ref.device)
    d = ((c_test - c_ref).abs() ** 2 * m[:, None]).sum((-1, -2, -3))
    r = ((c_ref.abs() ** 2) * m[:, None]).sum((-1, -2, -3))
    return torch.sqrt(d / r)
