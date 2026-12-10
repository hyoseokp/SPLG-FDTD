"""Volumetric (full 3D) dielectric structures in the 720 nm slab between the silica substrate and air.

  random_volumes      random densities rho (B, 72, N, N) on 10 nm voxels, in five families: 3D random fields,
                      multilayers, tapered or slanted sidewalls, extruded patterns, lattices of posts and holes
  octant_tensors      classical coarse-grid Hodge: full-tensor subpixel smoothing of every octant of every node,
                      (B, P, 8, 6, N, N) for the whole 60 nm grid, entries [xx, yy, zz, xy, xz, yz]
  reference_maps      diagonal anisotropic permittivity of the reference grids (20, 10 nm) at the Yee positions,
                      the 3D form of the convention of the extruded layers
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

import common as cm

VOX_NM = 10
NZV = cm.LAYER_NM // VOX_NM                  # 72 voxel layers in the slab
FAMILIES = ("field", "multilayer", "sidewall", "extruded", "lattice")
LATTICE_PITCH_NM = (200, 240, 480, 1200)     # training lattices; 300, 400, 600 and 800 nm are kept for testing


# ----------------------------------------------------------------------------- random structures
def _gauss3(x, sxy, sz):
    """Gaussian filter: periodic in x, y; along z on a field generated with margins (caller crops)."""
    Z, NY, N = x.shape[-3], x.shape[-2], x.shape[-1]
    kz = torch.fft.fftfreq(Z, device=x.device) * 2 * math.pi
    ky = torch.fft.fftfreq(NY, device=x.device) * 2 * math.pi
    k = torch.fft.fftfreq(N, device=x.device) * 2 * math.pi
    kz, ky, k = kz.to(x.dtype), ky.to(x.dtype), k.to(x.dtype)
    g = torch.exp(-0.5 * (kz[:, None, None] ** 2 * sz ** 2 + (ky[None, :, None] ** 2 + k[None, None, :] ** 2) * sxy ** 2))
    return torch.fft.ifftn(torch.fft.fftn(x, dim=(-3, -2, -1)) * g, dim=(-3, -2, -1)).real


def _project(x, eta, beta, binary):
    if binary:
        return (x > eta).float()
    t = lambda v: math.tanh(beta * v) if isinstance(v, float) else torch.tanh(beta * v)
    return ((math.tanh(beta * eta) + t(x - eta)) / (math.tanh(beta * eta) + math.tanh(beta * (1 - eta)))).clamp(0, 1)


def _unit_field(shape, sxy, sz, gen, margin):
    Z = shape[0] + 2 * margin
    z = _gauss3(torch.randn(Z, *shape[1:], generator=gen), sxy, sz)[margin:margin + shape[0]]
    z = z / z.std()
    return torch.sigmoid(2.5 * z)


def _pattern2d(n, gen):
    """2D field before thresholding (same chain as the extruded layers)."""
    ell = math.exp(math.log(3) + float(torch.rand((), generator=gen)) * (math.log(20) - math.log(3)))
    z = cm._periodic_gauss(torch.randn(1, n, n, generator=gen), ell)
    z = z / z.std()
    return torch.sigmoid(2.5 * cm._periodic_gauss(z, 2.0))[0]


def _shift2d(x, sy, sx):
    """Sub-pixel periodic shift of a 2D field by (sy, sx) px."""
    n = x.shape[-1]
    k = torch.fft.fftfreq(n) * 2 * math.pi
    ph = torch.exp(-1j * (k[:, None] * sy + k[None, :] * sx))
    return torch.fft.ifft2(torch.fft.fft2(x) * ph).real


def random_volume(seed: int, n: int = cm.PERIOD_NM // VOX_NM) -> tuple[torch.Tensor, dict]:
    """One random density (72, n, n) in [0, 1] and its description; deterministic in the seed."""
    gen = torch.Generator().manual_seed(int(seed))
    u = lambda: float(torch.rand((), generator=gen))
    fam = FAMILIES[int(torch.multinomial(torch.tensor([0.35, 0.2, 0.2, 0.1, 0.15]), 1, generator=gen))]
    eta, beta, binary = 0.35 + 0.3 * u(), math.exp(u() * math.log(64)), u() < 0.4
    meta = dict(family=fam, eta=eta, beta=beta, binary=binary)
    if fam == "field":
        sxy = math.exp(math.log(3) + u() * (math.log(20) - math.log(3)))
        sz = math.exp(math.log(3) + u() * (math.log(40) - math.log(3)))
        x = _unit_field((NZV, n, n), sxy, sz, gen, margin=int(3 * sz) + 2)
        meta.update(ell_xy_nm=10 * sxy, ell_z_nm=10 * sz)
    elif fam == "multilayer":
        L = 2 + int(u() * 3)
        cuts = sorted(int(v) for v in (torch.randperm(NZV // 3 - 1, generator=gen)[:L - 1] + 1) * 3)
        edges = [0, *cuts, NZV]
        x = torch.empty(NZV, n, n)
        for a, b in zip(edges[:-1], edges[1:]):
            x[a:b] = _pattern2d(n, gen)
        meta.update(layers_nm=[10 * (b - a) for a, b in zip(edges[:-1], edges[1:])])
    elif fam == "sidewall":
        x2 = _pattern2d(n, gen)
        taper = (u() - 0.5) * 0.4                         # threshold change over the slab height
        ang = u() * 2 * math.pi
        slant = (u() < 0.5) * u() * 0.6                   # lateral shift per voxel layer (px), up to ~31 deg
        zz = (torch.arange(NZV) + 0.5) / NZV - 0.5
        x = torch.stack([_shift2d(x2, slant * k * math.sin(ang), slant * k * math.cos(ang)) for k in range(NZV)])
        x = x - taper * zz[:, None, None]
        meta.update(taper=taper, slant_px_per_layer=slant, slant_dir=ang)
    elif fam == "extruded":
        x = _pattern2d(n, gen)[None].expand(NZV, n, n).clone()
    else:
        px, py = [LATTICE_PITCH_NM[int(u() * len(LATTICE_PITCH_NM))] // VOX_NM for _ in range(2)]
        c = torch.arange(n, dtype=torch.float32)
        X = (c[None, :] % px) - px / 2 + 0.5
        Y = (c[:, None] % py) - py / 2 + 0.5
        shape = int(u() * 3)
        a, b = (0.2 + 0.6 * u()) * px / 2, (0.2 + 0.6 * u()) * py / 2
        if shape == 0:
            d = torch.hypot(X / a, Y / b)                    # ellipses
        elif shape == 1:
            d = torch.maximum((X / a).abs(), (Y / b).abs())  # rectangles
        else:
            d = (X / a).abs() + (Y / b).abs()                # diamonds
        taper = (u() - 0.5) * 0.6
        zz = (torch.arange(NZV) + 0.5) / NZV - 0.5
        inside = d[None] - taper * zz[:, None, None]       # tapered posts (or holes)
        x = torch.sigmoid((1.0 - inside) * 8.0)
        if u() < 0.4:
            x = 1 - x
        eta, beta, binary = 0.5, 64.0, True
        meta.update(pitch_nm=[10 * px, 10 * py], shape=shape, taper=taper, eta=eta, beta=beta, binary=binary)
    rho = _project(x.clamp(0, 1), eta, beta, binary)
    return rho, meta


# ----------------------------------------------------------------------------- coarse octant tensors
def _normals3(e, sigma=1.0):
    """Gradient of the Gaussian-smoothed permittivity (periodic x, y; edge-replicated along z), (B, 3, Z, N, N)."""
    pad = int(3 * sigma) + 1
    ep = torch.cat([e[:, :1].expand(-1, pad, -1, -1), e, e[:, -1:].expand(-1, pad, -1, -1)], 1)
    b = torch.stack([_gauss3(ep[i], sigma, sigma) for i in range(ep.shape[0])])[:, pad:pad + e.shape[1]]
    gx = 0.5 * (torch.roll(b, -1, -1) - torch.roll(b, 1, -1))
    gy = 0.5 * (torch.roll(b, -1, -2) - torch.roll(b, 1, -2))
    bz = torch.cat([b[:, :1], b, b[:, -1:]], 1)
    gz = 0.5 * (bz[:, 2:] - bz[:, :-2])
    return gx, gy, gz


def _kottke3(ea, ia, nx, ny, nz):
    """Inverse effective permittivity [xx, yy, zz, xy, xz, yz] of a window with mean normal (nx, ny, nz)."""
    nn = (nx * nx + ny * ny + nz * nz).clamp_min(1e-24).sqrt()
    ok = nn > 1e-12
    nx, ny, nz = [torch.where(ok, v / nn, torch.zeros_like(v)) for v in (nx, ny, nz)]
    t = 1.0 / ea
    d = ia - t
    return torch.stack([t + nx * nx * d, t + ny * ny * d, t + nz * nz * d, nx * ny * d, nx * nz * d, ny * nz * d], 1)


def slab_octant_tensors(rho: torch.Tensor, m: int = 6) -> torch.Tensor:
    """(B, 12, 8, 6, N, N) octant tensors of the coarse node planes inside the slab (node z = 30 + 60 k nm), from
    the 10 nm raster rho (B, 72, n, n); octant o = bx + 2 by + 4 bz, b* = 1 towards negative coordinates."""
    h = m // 2
    e = cm.eps_raster(rho)
    gx, gy, gz = _normals3(e)
    pools = [F.avg_pool3d(a[:, None], h, h)[:, 0] for a in (e, 1 / e, gx, gy, gz)]     # (B, 72/h, n/h, n/h)
    octs = []
    for o in range(8):
        bx, by, bz = o & 1, (o >> 1) & 1, (o >> 2) & 1
        sel = [torch.roll(p, shifts=(by, bx), dims=(-2, -1))[:, (1 - bz)::2, ::2, ::2] for p in pools]
        octs.append(_kottke3(*sel).permute(0, 2, 1, 3, 4))                          # (B, 12, 6, N, N)
    return torch.stack(octs, 2)                                                       # (B, 12, 8, 6, N, N)


def full_octant_tensors(T_slab: torch.Tensor, P: int, k0: int) -> torch.Tensor:
    """Octant tensors of the whole coarse grid: slab node planes k0..k0+11 from T_slab, silica below, air above."""
    B, _, _, _, N, _ = T_slab.shape
    iso = lambda e: torch.tensor([1 / e, 1 / e, 1 / e, 0, 0, 0], device=T_slab.device, dtype=T_slab.dtype).view(
        1, 1, 1, 6, 1, 1).expand(B, 1, 8, 6, N, N)
    planes = [iso(cm.EPS_SIO2)] * k0 + [T_slab] + [iso(1.0)] * (P - k0 - T_slab.shape[1])
    return torch.cat(planes, 1)


# ----------------------------------------------------------------------------- reference permittivity
def reference_maps(rho: torch.Tensor, dx_nm: int, z_nodes: np.ndarray):
    """Diagonal anisotropic permittivity at the Yee positions of a reference grid (dx_nm = 20 or 10) for every
    plane whose dx-window overlaps the slab: per component the dx^3 window centred on it, the mean permittivity,
    the mean inverse permittivity and the mean normal of the smoothed permittivity (substrate and air included),
    eps_cc = 1 / (n_c^2 <1/eps> + (1 - n_c^2) / <eps>). rho is (72, n, n) on 10 nm voxels.
    Returns {comp: {plane index: (N, N) map [y, x]}} with Ex, Ey on node planes and Ez on half planes."""
    up = 2                                                       # 5 nm raster
    m = dx_nm // (VOX_NM // up)
    pad = 12                                                     # 120 nm of silica / air on each side
    e = cm.eps_raster(rho).repeat_interleave(up, 0).repeat_interleave(up, 1).repeat_interleave(up, 2)
    n5 = e.shape[-1]
    e = torch.cat([torch.full((pad * up, n5, n5), cm.EPS_SIO2, device=e.device), e,
                   torch.ones(pad * up, n5, n5, device=e.device)], 0)
    z0 = -pad * VOX_NM                                           # z of the raster bottom (nm)
    gx, gy, gz = [g[0] for g in _normals3_full(e[None], sigma=2.0)]
    h5 = VOX_NM / up
    out = {"x": {}, "y": {}, "z": {}}
    Zr = e.shape[0]
    for comp in ("x", "y", "z"):
        zs = z_nodes if comp != "z" else z_nodes[:-1] + dx_nm / 2
        for kk, zc in enumerate(zs):
            lo = (zc - dx_nm / 2 - z0) / h5
            if lo < 0 or lo + m > Zr or zc + dx_nm / 2 <= 0 or zc - dx_nm / 2 >= cm.LAYER_NM:
                continue
            lo = int(round(lo))
            sl = slice(lo, lo + m)
            sy = m // 2 if comp in ("x", "z") else 0                 # window origin shift (Ex at j*dx in y, etc.)
            sx = m // 2 if comp in ("y", "z") else 0
            pool = lambda a: F.avg_pool2d(torch.roll(a[sl].mean(0), shifts=(sy, sx), dims=(-2, -1))[None, None], m, m)[0, 0]
            ea, ia = pool(e), pool(1 / e)
            nx, ny, nz = pool(gx), pool(gy), pool(gz)
            nn = (nx * nx + ny * ny + nz * nz).clamp_min(1e-24).sqrt()
            nc = {"x": nx, "y": ny, "z": nz}[comp] / nn
            nc = torch.where(nn > 1e-12, nc, torch.zeros_like(nc))
            out[comp][kk] = (1.0 / (nc * nc * ia + (1 - nc * nc) / ea)).cpu().numpy()
    return out


def _normals3_full(e, sigma):
    """Like _normals3 but for a raster that already contains the substrate and the air (edge-replicated)."""
    return _normals3(e, sigma)


def _gauss1(x, sigma, dim, circular):
    """Truncated (4 sigma) Gaussian along one axis of a 3D tensor (circular or edge-replicated)."""
    r = int(math.ceil(4 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    w = torch.exp(-0.5 * (t / sigma) ** 2)
    w = w / w.sum()
    xm = x.movedim(dim, -1)
    shp = xm.shape
    xm = xm.reshape(-1, 1, shp[-1])
    xm = F.pad(xm, (r, r), mode="circular" if circular else "replicate")
    return F.conv1d(xm, w.view(1, 1, -1)).reshape(shp).movedim(-1, dim)


def reference_maps_local(rho: torch.Tensor, dx_nm: int, z_nodes: np.ndarray, sigma: float = 2.0):
    """reference_maps for large domains: the same windows and formula, with the smoothing done by truncated
    separable Gaussians on the rows each plane needs, so that memory scales with one plane."""
    up = 2
    m = dx_nm // (VOX_NM // up)
    h5 = VOX_NM / up
    ctx = int(math.ceil(4 * sigma)) + 2
    n5 = rho.shape[-1] * up
    Zs = rho.shape[0] * up
    eps_row = lambda zi: (torch.full((n5, n5), cm.EPS_SIO2, device=rho.device) if zi < 0 else
                          torch.ones(n5, n5, device=rho.device) if zi >= Zs else
                          cm.eps_raster(rho[zi // up]).repeat_interleave(up, 0).repeat_interleave(up, 1))
    out = {"x": {}, "y": {}, "z": {}}
    for comp in ("x", "y", "z"):
        zs = z_nodes if comp != "z" else z_nodes[:-1] + dx_nm / 2
        for kk, zc in enumerate(zs):
            if zc + dx_nm / 2 <= 0 or zc - dx_nm / 2 >= cm.LAYER_NM:
                continue
            lo = int(round((zc - dx_nm / 2) / h5))                    # first raster row of the window (5 nm rows)
            rows = list(range(lo - ctx, lo + m + ctx))
            e = torch.stack([eps_row(zi) for zi in rows])             # (R, n5, n5)
            b = _gauss1(_gauss1(_gauss1(e, sigma, 0, False), sigma, 1, True), sigma, 2, True)
            gx = 0.5 * (torch.roll(b, -1, -1) - torch.roll(b, 1, -1))
            gy = 0.5 * (torch.roll(b, -1, -2) - torch.roll(b, 1, -2))
            gz = torch.zeros_like(b)
            gz[1:-1] = 0.5 * (b[2:] - b[:-2])
            sl = slice(ctx, ctx + m)
            sy = m // 2 if comp in ("x", "z") else 0
            sx = m // 2 if comp in ("y", "z") else 0
            pool = lambda a: F.avg_pool2d(torch.roll(a[sl].mean(0), shifts=(sy, sx), dims=(-2, -1))[None, None], m, m)[0, 0]
            ea, ia = pool(e), pool(1 / e)
            nx, ny, nz = pool(gx), pool(gy), pool(gz)
            nn = (nx * nx + ny * ny + nz * nz).clamp_min(1e-24).sqrt()
            nc = {"x": nx, "y": ny, "z": nz}[comp] / nn
            nc = torch.where(nn > 1e-12, nc, torch.zeros_like(nc))
            out[comp][kk] = (1.0 / (nc * nc * ia + (1 - nc * nc) / ea)).cpu().numpy()
    return out
