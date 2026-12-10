"""SiN / SiO2 multilayer metasurfaces on 20 nm voxels (the parametrization of the CMOS-compatible lens) for the
reference grids (20, 10 nm) and the learned coarse grid (60 nm).

Device: a SiN stack of total height H (3840 nm = 64 coarse cells: 1, 2, 4, 8 or 16 equal layers of 3840 ... 240 nm,
or mixtures of 240 - 1920 nm layers, stacked directly, every interface on a 60 nm plane), each layer a freeform SiN
pattern extruded through its thickness with SiO2 gap fill (planarized; minimum line / space 102 nm for all stacks,
5 voxels = 100 nm here), embedded in SiO2: substrate below, SiO2 cladding above the stack, air above the cladding,
where the exit plane lies.

Material: LPCVD Si3N4 with the Sellmeier of K. Luke et al., Opt. Lett. 40, 4823 (2015),
n^2 = 1 + 3.0249 L^2 / (L^2 - 0.1353406^2) + 40314 L^2 / (L^2 - 1239.842^2), L in um (n = 2.09 at 420 nm, 2.04 at
670 nm), as a lossless Lorentz model fitted per grid in the discrete time domain of the explicit ADE of cuda_yee
(fit_poles, as tio2.fit_poles); SiO2 non-dispersive (common.N_SIO2). A voxel of density rho has permittivity
eps_SiO2 + rho (eps_SiN(w) - eps_SiO2), so every edge of the aligned 20 / 10 nm grids has
eps_edge(w) = eps_inf_edge + W_edge (eps_SiN(w) - eps_inf_SiN) with W_edge its mean density.

Layout (install): z from -1080 nm (PML 480 nm, source at -480 nm in the silica), the stack [0, H], SiO2 cladding
[H, H + clad], air above, exit monitor 480 nm above the cladding, 600 nm to the top of the domain (PML 480 nm); every
interface on node planes of the 60, 20 and 10 nm grids. common.LAYER_NM is set to the device top H + clad, from which
lens_eval measures the focal length. Default simulated time 130 fs: the time-window residual of the exit orders of the
stack (second internal pass ~1e-3, guided-resonance tails of periodic freeform stacks; measured for 4080 nm) is then
at or below that of a 1920 nm stack at 70 fs.

  install(H_nm, T_fs, clad_nm)   switch common to this layout before building grids
  fit_poles                      discrete pole fit for a grid
  reference_edges                per-edge eps_inf and pole weights on a 20 or 10 nm grid
  coarse_classical_fast          60 nm octant tensors of eps_inf and per-edge pole weights (prep_cuda kernel with
                                 the SiO2 gap fill and cladding)
  node_window_volume             padded normalized-permittivity volume of the closure input windows
  random_sin                     random multilayer stacks (freeform, D4-symmetric, lens-like radial layers)
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

import common as cm
import tio2

LUKE2015 = ((3.0249, 0.1353406 ** 2), (40314.0, 1239.842 ** 2))       # (B, C [um^2])
VOX_NM = 20
LAMBDA_REF_NM = 540.0
STACKS = {1: (3840,), 2: (1920,) * 2, 4: (960,) * 4, 8: (480,) * 8, 16: (240,) * 16}  # the compared designs
MIXED = ((240,) * 4 + (960,) * 3, (480,) * 4 + (1920,), (960, 240, 240, 480, 960, 960), (1920, 480, 480, 240, 240, 480),
         (240, 480, 960, 1920, 240))                                   # thin and thick layers, 240 - 1920 nm
MINF_VOX = 5                                                           # minimum line / space (voxels), all stacks
SRC_GAP_NM, MON_GAP_NM, PML_NM = (int(os.environ.get(k, 480)) for k in ("LH_SIN_SRC_GAP", "LH_SIN_MON_GAP", "LH_SIN_PML"))
Z_LO_NM = -(PML_NM + 120 + SRC_GAP_NM)                                 # -1080 with the default gaps of the data set
H_NM, CLAD_NM = 3840, 600                                              # set by install


def n_sin(lam_nm):
    L2 = (np.asarray(lam_nm, dtype=np.float64) * 1e-3) ** 2
    return np.sqrt(1 + sum(B * L2 / (L2 - C) for B, C in LUKE2015))


def eps_ref():
    return float(n_sin(LAMBDA_REF_NM) ** 2)


# ----------------------------------------------------------------------------- layout
def install(H_nm: int = 3840, T_fs: float = 130.0, clad_nm: int = 600):
    """Switch common to the SiN stack layout (see the module docstring)."""
    global H_NM, CLAD_NM
    assert H_nm % 60 == 0 and clad_nm % 60 == 0 and clad_nm > 0
    H_NM, CLAD_NM = H_nm, clad_nm
    top = H_nm + clad_nm
    cm.LAYER_NM = top                                                  # focal length measured from the device top
    cm.Z_LO_NM, cm.Z_HI_NM = Z_LO_NM, top + MON_GAP_NM + 120 + PML_NM
    cm.SRC_Z_NM, cm.MON_Z_NM = -SRC_GAP_NM, top + MON_GAP_NM
    cm.T_PHYS_S = T_fs * 1e-15

    def grid_spec(dx_nm: int) -> dict:
        nz = (cm.Z_HI_NM - cm.Z_LO_NM) // dx_nm
        z = cm.Z_LO_NM + dx_nm * np.arange(nz + 1)
        k_src, k_mon = int(round((cm.SRC_Z_NM - cm.Z_LO_NM) / dx_nm)), int(round((cm.MON_Z_NM - cm.Z_LO_NM) / dx_nm))
        assert z[k_src] == cm.SRC_Z_NM and z[k_mon] == cm.MON_Z_NM and np.isclose(z, 0).any() and np.isclose(z, top).any()
        mat = np.where(z < 0, 0, np.where(z <= H_nm, 1, np.where(z < top, 0, 2))).astype(np.int64)
        return dict(dx_nm=dx_nm, nx=cm.PERIOD_NM // dx_nm, nz=nz, z_nodes=z, k_src=k_src, k_mon=k_mon, plane_mat=mat,
                    layer_planes=np.flatnonzero(mat == 1), pml=PML_NM // dx_nm, m=dx_nm // 10,
                    k_slab=(int(round(-Z_LO_NM / dx_nm)), int(round((H_nm - Z_LO_NM) / dx_nm))),
                    k_air=int(round((top - Z_LO_NM) / dx_nm)))
    cm.grid_spec = grid_spec
    return grid_spec


def fit_poles(dx_nm, dt_cells, npoles=2, lam_lo=400.0, lam_hi=700.0, eps_inf_min=2.0, lam0_nm=(140.0, 1.24e6)):
    """(eps_inf, [(S_q, w0_q^2)], max |dn|) of the explicit ADE at time step dt_cells (grid units), least squares in n
    over [lam_lo, lam_hi] against the Luke 2015 Sellmeier, with eps_inf >= eps_inf_min (stability of the explicit
    pole coupling, as for TiO2): one UV pole and one far-infrared pole (the phonon term of the Sellmeier, which in the
    visible acts as -B (L / L0)^2; the fit puts it at w0 ~ 0), |dn| ~ 1e-4 (one UV pole alone: 9e-4)."""
    from scipy.optimize import least_squares
    lam = np.linspace(lam_lo, lam_hi, 601)
    w = 2 * np.pi * dx_nm / lam
    Wd2 = (2 / dt_cells * np.sin(w * dt_cells / 2)) ** 2
    target = n_sin(lam)

    def parts(x):
        coef = [(x[1 + 2 * q] ** 2, (2 * np.pi * dx_nm / (lam0_nm[q] * x[2 + 2 * q] ** 2)) ** 2) for q in range(npoles)]
        return eps_inf_min + x[0] ** 2, coef

    def model(x):
        ei, coef = parts(x)
        return ei + sum(S / (w2 - Wd2) for S, w2 in coef)

    best = None
    for s0 in (0.1, 0.3, 0.6, 1.0):
        x0 = [0.3] + [s0, 1.0] * npoles
        r = least_squares(lambda x: np.sqrt(np.clip(model(x), 1e-6, None)) - target, x0, xtol=1e-15, ftol=1e-15,
                          max_nfev=20000)
        err = float(np.abs(np.sqrt(np.clip(model(r.x), 1e-6, None)) - target).max())
        if best is None or err < best[1]:
            best = (r.x, err)
    ei, coef = parts(best[0])
    coef = [(float(S), float(w2)) for S, w2 in coef]
    assert all(math.sqrt(w2) * dt_cells < 2 for _, w2 in coef), "pole too fast for the time step"
    return float(ei), coef, best[1]


# ----------------------------------------------------------------------------- reference grids (20, 10 nm)
def _raster10(rho):
    """Density and background permittivity on 10 nm layers from Z_LO to Z_HI (rho: (Z, n, n) voxels of 20 nm)."""
    below, above = -Z_LO_NM // 10, (cm.Z_HI_NM - H_NM) // 10
    d = rho.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2)
    z = lambda m: torch.zeros(m, *d.shape[1:], device=rho.device, dtype=rho.dtype)
    d = torch.cat([z(below), d, z(above)], 0)
    zc = Z_LO_NM + 10 * torch.arange(d.shape[0]) + 5                      # layer centres
    bg = torch.where(zc < H_NM + CLAD_NM, cm.EPS_SIO2, 1.0).to(rho.device, rho.dtype)
    return d, bg


def reference_edges(rho, dx_nm, eps_inf_sin):
    """Per-edge eps_inf (Ex, Ey on node planes, Ez on half planes) and pole weights W for a 20 or 10 nm grid."""
    r = dx_nm // 10
    d, bg = _raster10(rho)
    bg3 = bg[:, None, None].expand_as(d)
    eps, W = [], []
    for comp in ("x", "y", "z"):
        w = tio2._edge_means(d, r, comp)
        b = tio2._edge_means(bg3, r, comp)
        W.append(w)
        eps.append(b + w * (eps_inf_sin - cm.EPS_SIO2))
    return eps, W


# ----------------------------------------------------------------------------- coarse classical (60 nm)
def coarse_classical_fast(rho, eps_inf_sin, P, sigma=0.5):
    """60 nm octant tensors (B, P, 8, 6, N, N) of eps_inf and per-edge pole weights (Wx, Wy, Wz): octant means of the
    voxels with SiO2 gap fill, subpixel-smoothed tensor linearized at the mid-band SiN permittivity (prep_cuda.classical), silica
    outside the stack up to the cladding top, air above."""
    import prep_cuda
    import yee3d_torch as yt
    spec = cm.grid_spec(60)
    T, Bd = prep_cuda.classical(rho, tio2._smoothed(rho, sigma), P, spec["k_slab"][0], eps_ref(), eps_inf_sin, cm.EPS_SIO2,
                                eps_bg=cm.EPS_SIO2, k_air=spec["k_air"])
    return T, yt.oct_diagonals(Bd)


def node_window_volume(rho, net0, nnet):
    """(B, 1, 3 nnet + 1, ny + 3, n + 3): the permittivity, normalized as (eps - 1) / (eps_ref - 1), whose stride-3
    4x4x4 windows are the closure inputs of the nodes of planes net0 .. net0 + nnet - 1 (silica below the stack and in
    the cladding; the windows never reach the air)."""
    er = eps_ref()
    B_, Z, ny, n = rho.shape
    k0 = cm.grid_spec(60)["k_slab"][0]
    first = 3 * (net0 - k0) - 2
    last = 3 * (net0 + nnet - 1 - k0) + 2
    below, above = max(-first, 0), max(last - Z, 0)
    assert 20 * above <= CLAD_NM, "closure windows reach the air above the cladding"
    fs = (cm.EPS_SIO2 - 1) / (er - 1)
    f = fs + rho * (er - cm.EPS_SIO2) / (er - 1)
    f = torch.cat([torch.full((B_, below, ny, n), fs, device=rho.device, dtype=rho.dtype), f,
                   torch.full((B_, above, ny, n), fs, device=rho.device, dtype=rho.dtype)], 1)[:, first + below:last + below]
    return F.pad(f[:, None], (2, 1, 2, 1, 0, 0), mode="circular")


# ----------------------------------------------------------------------------- random stacks
def _d4(x):
    """D4 average of a periodic (..., n, n) field about the domain centre (a voxel boundary)."""
    imgs = [x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)]
    imgs += [t.transpose(-1, -2) for t in imgs]
    return sum(imgs) / 8


def _disk_ops(r):
    """Dilation and erosion of a binary periodic (n, n) pattern by the disk of radius r voxels."""
    R = int(math.ceil(r))
    d = torch.arange(-R, R + 1, dtype=torch.float32)
    disk = ((d[None, :] ** 2 + d[:, None] ** 2) <= r * r + 1e-6).float()[None, None]
    conv = lambda t: F.conv2d(F.pad(t[None, None], (R, R, R, R), mode="circular"), disk)[0, 0]
    return (lambda t: (conv(t) > 0.5).float()), (lambda t: (conv(t) > disk.sum() - 0.5).float())


def _morph(b, r):
    """Minimum line / space of a binary (n, n) pattern: opening then closing by the disk of radius r voxels, the
    bridges that the closing puts across narrow gaps (removed again by an opening) carved out to the disk width,
    repeated until the pattern is invariant under both; then the same with the minimum disk (MINF_VOX), so that every
    solid and every void voxel lies in a MINF_VOX-wide disk of its own phase (the disk is D4 symmetric: symmetric
    patterns stay symmetric)."""
    for rr in sorted({r, MINF_VOX / 2}, reverse=True):
        dil, ero = _disk_ops(rr)
        for _ in range(40):
            c = ero(dil(dil(ero(b))))
            o = dil(ero(c))
            if torch.equal(o, c) and torch.equal(ero(dil(c)), c):
                break
            b = o * (1 - dil(c - o))
        b = c
    return b


def _layer(gen, n, kind, minf_vox):
    """One freeform layer pattern (n, n) in [0, 1] (kind: freeform, d4 or radial) and its description."""
    u = lambda: float(torch.rand((), generator=gen))
    eta = 0.25 + 0.5 * u()
    binary = u() < 0.7
    beta = math.exp(math.log(4) + u() * (math.log(64) - math.log(4)))
    if kind == "radial":                                     # lens-like: rings with varying period and width
        c = (torch.arange(n, dtype=torch.float32) + 0.5) - n / 2
        r = torch.hypot(c[None, :], c[:, None]) * VOX_NM * 1e-3          # um
        a2 = (0.5 + 4 * u()) * (1 if u() < 0.5 else -1)                  # quadratic phase (rad / um^2)
        a1 = 6 * u()
        x = torch.cos(a2 * r ** 2 + a1 * r + 2 * math.pi * u())
        nz = cm._periodic_gauss(torch.randn(1, n, n, generator=gen), minf_vox / 2)[0]
        x = cm._periodic_gauss((x + 0.4 * nz / nz.std())[None], minf_vox / 4)[0]
        meta = dict(kind=kind, a2=a2, a1=a1)
    else:
        ell = math.exp(math.log(minf_vox) + u() * (math.log(5 * minf_vox) - math.log(minf_vox)))
        x = cm._periodic_gauss(torch.randn(1, n, n, generator=gen), ell / 2)[0]
        if kind == "d4":
            x = _d4(x)
        meta = dict(kind=kind, ell_nm=VOX_NM * ell)
    x = torch.sigmoid(2.5 * (x - x.mean()) / x.std().clamp_min(1e-6))
    if binary:
        rho = (x > eta).float()
        if kind == "d4":
            rho = (_d4(rho) > 0.5).float()
        rho = _morph(rho, minf_vox / 2)
    else:
        rho = ((math.tanh(beta * eta) + torch.tanh(beta * (x - eta))) / (math.tanh(beta * eta) + math.tanh(beta * (1 - eta)))).clamp(0, 1)
        if kind == "d4":
            rho = _d4(rho)                                   # exact symmetry after the steep projection
    meta.update(eta=eta, binary=binary, beta=None if binary else beta, fill=float(rho.mean()), minf_nm=VOX_NM * minf_vox)
    return rho, meta


def random_sin(seed: int, n: int | None = None):
    """Random 20 nm voxel densities (H/20, n, n) of a SiN stack, deterministic in the seed: 1, 2 or 4 equal layers or a
    mixed-thickness stack, each layer an independent smooth freeform pattern extruded through its thickness, with
    minimum line / space MINF_VOX voxels or more (sampled per layer, the same for all stacks); samples D4-symmetric,
    asymmetric or lens-like radial; in multilayer stacks occasionally an empty or full layer or a layer repeated with
    a +-1 voxel misalignment."""
    n = n or cm.PERIOD_NM // VOX_NM
    gen = torch.Generator().manual_seed(int(seed))
    u = lambda: float(torch.rand((), generator=gen))
    stack = int(u() * (len(STACKS) + 1))                     # 1, 2, 4, 8, 16 layers or mixed, evenly
    if stack < len(STACKS):
        th = STACKS[sorted(STACKS)[stack]]
    else:
        th = MIXED[int(u() * len(MIXED))]
        th = th[::-1] if u() < 0.5 else th
    assert sum(th) == H_NM, "random_sin covers the 3840 nm stack (sin.STACKS)"
    sym = ("asym", "d4", "radial")[int(torch.multinomial(torch.tensor([0.5, 0.35, 0.15]), 1, generator=gen))]
    layers, metas, prev = [], [], None
    for t in th:
        v = u()
        if len(th) > 1 and v < 0.05:
            rho, meta = torch.zeros(n, n), dict(kind="empty")
        elif len(th) > 1 and v < 0.08:
            rho, meta = torch.ones(n, n), dict(kind="full")
        elif len(th) > 1 and prev is not None and v < 0.2:
            sh = [int(u() * 3) - 1, int(u() * 3) - 1] if sym == "asym" else [0, 0]
            rho, meta = torch.roll(prev, sh, (0, 1)), dict(kind="repeat", shift=sh)
        else:
            kind = {"asym": "freeform", "d4": "d4", "radial": "radial" if u() < 0.7 else "d4"}[sym]
            rho, meta = _layer(gen, n, kind, MINF_VOX + int(8 * u() ** 2))
        prev = rho
        layers.append(rho[None].expand(t // VOX_NM, n, n))
        metas.append(dict(meta, thickness_nm=t))
    stack_name = "mixed" if stack == len(STACKS) else f"{len(th)}x{th[0]}"
    return torch.cat(layers, 0).contiguous(), dict(family=f"{stack_name}-{sym}", stack=stack_name, sym=sym,
                                                   stack_nm=list(th), layers=metas)
