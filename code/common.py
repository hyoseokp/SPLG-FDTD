"""Shared geometry, materials, pattern generator and subpixel averaging for the learned-Hodge study.

Layout (physical z, nm): SiO2 substrate below z=0, SiN layer 0..720, air above. Layer interfaces lie on
half-integer planes of every grid with an odd ratio to 20 nm (20, 60, 100 nm), so every node plane owns a
dual slab of one material: Ex, Ey (on node planes) see that slab, and Ez (on half planes) sits on the
interface as a normal component with the harmonic mean of its two slabs.
Grids nest: the 60 nm nodes are 20 nm nodes. Lateral faces are periodic with a 3.6 um period.
"""
from __future__ import annotations

import math

import numpy as np
import torch

C0 = 299792458.0
import os as _os
LAMBDAS_NM = (420, 450, 470, 510, 540, 570, 600, 635, 670)
if "LH_LAMBDAS_NM" in _os.environ:                              # dense spectral probes only
    LAMBDAS_NM = tuple(float(v) for v in _os.environ["LH_LAMBDAS_NM"].split(","))
N_SIN, N_SIO2 = 2.0, 1.444
EPS_SIN, EPS_SIO2 = N_SIN ** 2, N_SIO2 ** 2
PIX_NM = 10                     # design raster
PERIOD_NM = int(_os.environ.get("LH_PERIOD_NM", "2400"))   # lateral period (training patches 2.4 um)
LAYER_NM = 720                  # SiN thickness
Z_LO_NM, Z_HI_NM = -1050, 1770  # domain (nodes of the 20 and 60 nm grids)
SRC_Z_NM = -450                 # soft plane source (substrate)
MON_Z_NM = 1170                 # exit monitor (air, 450 nm above the layer)
PML_NM = 480
T_PHYS_S = 50e-15               # common physical time window of every grid


def grid_spec(dx_nm: int) -> dict:
    """Node counts and plane indices of a uniform grid with spacing dx_nm (20, 60 or 100 nm).

    plane_mat[k] is the material of the dual slab of node plane k: 0 substrate, 1 layer, 2 air."""
    assert PERIOD_NM % dx_nm == 0 and (Z_HI_NM - Z_LO_NM) % dx_nm == 0 and dx_nm % (2 * PIX_NM) == 0
    nz = (Z_HI_NM - Z_LO_NM) // dx_nm
    z_nodes = Z_LO_NM + dx_nm * np.arange(nz + 1)
    k_src = int(round((SRC_Z_NM - Z_LO_NM) / dx_nm))
    k_mon = int(round((MON_Z_NM - Z_LO_NM) / dx_nm))
    assert z_nodes[k_src] == SRC_Z_NM and z_nodes[k_mon] == MON_Z_NM
    for face in (0, LAYER_NM):   # interfaces on half planes
        assert np.any(np.isclose(z_nodes[:-1] + dx_nm / 2, face)), f"interface {face} nm is not a half plane of {dx_nm} nm"
    plane_mat = np.where(z_nodes < 0, 0, np.where(z_nodes < LAYER_NM, 1, 2)).astype(np.int64)
    return dict(dx_nm=dx_nm, nx=PERIOD_NM // dx_nm, nz=nz, z_nodes=z_nodes, k_src=k_src, k_mon=k_mon,
                plane_mat=plane_mat, layer_planes=np.flatnonzero(plane_mat == 1), pml=PML_NM // dx_nm, m=dx_nm // PIX_NM)


# ----------------------------------------------------------------------------- patterns (10 nm raster)
def _periodic_gauss(x: torch.Tensor, sigma_px) -> torch.Tensor:
    """Periodic Gaussian filter over the last two axes; sigma_px scalar or (B,) tensor."""
    ky = torch.fft.fftfreq(x.shape[-2], device=x.device) * 2 * math.pi
    kx = torch.fft.fftfreq(x.shape[-1], device=x.device) * 2 * math.pi
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    s = torch.as_tensor(sigma_px, device=x.device, dtype=x.dtype).reshape(-1, 1, 1)
    return torch.fft.ifft2(torch.fft.fft2(x) * torch.exp(-0.5 * k2 * s ** 2)).real


def random_patterns(batch: int, gen: torch.Generator, device="cpu", n=PERIOD_NM // PIX_NM) -> dict:
    """Random freeform densities in [0,1] following the NCS design chain (filter 20 nm, tanh projection).

    Feature correlation length 30-200 nm, threshold 0.35-0.65, sharpness 1-64 or hard binary (35%)."""
    f = lambda *s: torch.rand(*s, generator=gen, device=device)
    ell = torch.exp(math.log(3) + f(batch) * (math.log(20) - math.log(3)))
    z = _periodic_gauss(torch.randn(batch, n, n, generator=gen, device=device), ell)
    z = z / z.flatten(1).std(1)[:, None, None]
    x = torch.sigmoid(2.5 * _periodic_gauss(z, 2.0))
    eta = (0.35 + 0.3 * f(batch))[:, None, None]
    beta = torch.exp(f(batch) * math.log(64))[:, None, None]
    binary = (f(batch) < 0.35)[:, None, None]
    proj = (torch.tanh(beta * eta) + torch.tanh(beta * (x - eta))) / (torch.tanh(beta * eta) + torch.tanh(beta * (1 - eta)))
    rho = torch.where(binary, (x > eta).float(), proj)
    return dict(rho=rho.clamp(0, 1), ell_px=ell, eta=eta.flatten(), beta=torch.where(binary.flatten(), torch.inf, beta.flatten()))


def eps_raster(rho: torch.Tensor) -> torch.Tensor:
    return 1.0 + rho * (EPS_SIN - 1.0)


def _normals(rho: torch.Tensor, sigma_px=1.0):
    """Unit outward-ish interface normal field on the raster (gradient of the blurred density)."""
    b = _periodic_gauss(rho, sigma_px)
    gx = 0.5 * (torch.roll(b, -1, -1) - torch.roll(b, 1, -1))
    gy = 0.5 * (torch.roll(b, -1, -2) - torch.roll(b, 1, -2))
    return gx, gy


def _pool(a: torch.Tensor, m: int, shift_x: int, shift_y: int) -> torch.Tensor:
    """Mean over m x m windows whose origin is shifted by (shift_x, shift_y) raster px (periodic)."""
    a = torch.roll(a, shifts=(shift_y, shift_x), dims=(-2, -1))
    return torch.nn.functional.avg_pool2d(a[:, None], m, m)[:, 0]


def _kottke_inv(e_avg, inv_avg, nx, ny):
    """Inverse effective permittivity (xx, xy, yy, zz) of a window with in-plane normal (nx, ny)."""
    nn = nx * nx + ny * ny
    ok = nn > 1e-12
    nx = torch.where(ok, nx / nn.clamp_min(1e-12).sqrt(), torch.zeros_like(nx))
    ny = torch.where(ok, ny / nn.clamp_min(1e-12).sqrt(), torch.zeros_like(ny))
    tang = 1.0 / e_avg
    return (nx * nx * inv_avg + (1 - nx * nx) * tang, nx * ny * (inv_avg - tang),
            ny * ny * inv_avg + (1 - ny * ny) * tang, tang)


def diagonal_layer_eps(rho: torch.Tensor, m: int, n_sigma: float = 1.0):
    """NCS/TorchFDTD reference convention: per E component, the m x m window centred on it, diagonal part of
    the anisotropic average (eps_xx from Ex window, eps_yy from Ey window, eps_zz = <eps> on the node window).
    Returns 2D maps (B, N, N) of eps_xx at Ex, eps_yy at Ey, eps_zz at Ez positions (index [y, x])."""
    e = eps_raster(rho)
    gx, gy = _normals(rho, n_sigma)
    h = m // 2
    out = []
    for comp, (sx, sy) in (("x", (0, h)), ("y", (h, 0)), ("z", (h, h))):
        ea, ia = _pool(e, m, sx, sy), _pool(1 / e, m, sx, sy)
        nx, ny = _pool(gx, m, sx, sy), _pool(gy, m, sx, sy)
        ixx, _, iyy, izz = _kottke_inv(ea, ia, nx, ny)
        out.append(1 / ixx if comp == "x" else 1 / iyy if comp == "y" else 1 / izz)
    return out


def octant_layer_tensors(rho: torch.Tensor, m: int) -> torch.Tensor:
    """Full-tensor subpixel (Werner-Bauer-Cary-type triplets): for every node and in-plane quadrant
    (qx, qy) in {+,-}^2 the inverse tensor of the quarter cell [node, node + (qx, qy) m/2].
    Returns (B, 4, 4, N, N): quadrant index q = 2*(qy=='-') + (qx=='-'), entries (xx, xy, yy, zz)."""
    e = eps_raster(rho)
    gx, gy = _normals(rho)
    h = m // 2
    pools = [torch.nn.functional.avg_pool2d(a[:, None], h, h)[:, 0] for a in (e, 1 / e, gx, gy)]  # (B, 2N, 2N)
    quads = []
    for qy in (0, 1):
        for qx in (0, 1):
            # quarter cell of node (j, i): half-block (2j + (0 if + else -1), 2i + ...)
            sel = [torch.roll(p, shifts=(qy, qx), dims=(-2, -1))[:, ::2, ::2] for p in pools]
            quads.append(torch.stack(_kottke_inv(sel[0], sel[1], sel[2], sel[3]), 1))
    return torch.stack(quads, 1)


def frequencies_hz():
    return np.array([C0 / (l * 1e-9) for l in LAMBDAS_NM])
