"""Dispersive TiO2 volumes on 20 nm voxels (the parametrization of the volumetric lens) for the reference grids
(20, 10 nm) and the learned coarse grid (60 nm).

Material: Siefke 2016 ALD TiO2, two-term Sellmeier n^2 = 1 + sum B L^2 / (L^2 - C), as a lossless two-pole Lorentz
model fitted per grid in the discrete time domain of the explicit leapfrog ADE of cuda_yee: at frequency w the
discrete permittivity is eps_inf + sum S_q / (w0_q^2 - Wd^2), Wd = (2 / dt) sin(w dt / 2). Voxels mix air and TiO2
linearly in permittivity with density rho in [0, 1], as in the lens design.

Layout (install): silica below z = 0, the slab [0, H] of voxels, air above; the slab faces, the source and the exit
monitor lie on node planes of the 60, 20 and 10 nm grids, so the grid nodes are voxel corners in all three
directions. Every E component of the 20 and 10 nm grids then lies inside a voxel or on voxel faces parallel to itself,
and the exact tangential (arithmetic) mean of its neighbouring voxels is linear in rho and in eps(w):
eps_edge(w) = eps_inf_edge + W_edge (eps_TiO2(w) - eps_inf_TiO2), W_edge the mean density.

  install(H_nm, T_fs)   switch common to this layout (grid_spec, window, monitor) before building grids
  fit_poles             discrete pole fit for a grid
  reference_edges       per-edge eps_inf and pole weights on a 20 or 10 nm grid
  octants_diag          octant tensors reproducing given per-edge diagonals (no couplings)
  coarse_classical      60 nm octant tensors of eps_inf and per-edge pole weights: subpixel smoothing linearized at
                        the mid-band TiO2 permittivity, eps_eff(eps_T) = eps_K(eps_ref) + B (eps_T - eps_ref)
  random_tio2           random voxel densities (3D fields, multilayers, sidewalls, lattices)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

import common as cm

SIEFKE2016 = ((0.6377579417631474, 0.09932777016261009), (3.5250338280915408, 0.034835477625238975))
VOX_NM = 20
LAMBDA_REF_NM = 540.0
Z_LO_NM, SRC_GAP_NM, MON_GAP_NM, PML_NM = -1080, 480, 480, 480
LATTICE_PITCH_NM = (200, 240, 480, 1200)


def n_sellmeier(lam_nm):
    L2 = (np.asarray(lam_nm, dtype=np.float64) * 1e-3) ** 2
    return np.sqrt(1 + sum(B * L2 / (L2 - C) for B, C in SIEFKE2016))


# ----------------------------------------------------------------------------- layout
def install(H_nm: int = 1200, T_fs: float = 60.0):
    """Switch common to the TiO2 slab layout: z from -1080 nm to H + 1080 nm, source at -480 nm, monitor at H + 480 nm."""
    assert H_nm % 60 == 0
    cm.LAYER_NM = H_nm
    cm.Z_LO_NM, cm.Z_HI_NM = Z_LO_NM, H_nm - Z_LO_NM
    cm.SRC_Z_NM, cm.MON_Z_NM = -SRC_GAP_NM, H_nm + MON_GAP_NM
    cm.T_PHYS_S = T_fs * 1e-15

    def grid_spec(dx_nm: int) -> dict:
        nz = (cm.Z_HI_NM - cm.Z_LO_NM) // dx_nm
        z = cm.Z_LO_NM + dx_nm * np.arange(nz + 1)
        k_src, k_mon = int(round((cm.SRC_Z_NM - cm.Z_LO_NM) / dx_nm)), int(round((cm.MON_Z_NM - cm.Z_LO_NM) / dx_nm))
        assert z[k_src] == cm.SRC_Z_NM and z[k_mon] == cm.MON_Z_NM and np.isclose(z, 0).any() and np.isclose(z, H_nm).any()
        mat = np.where(z < 0, 0, np.where(z <= H_nm, 1, 2)).astype(np.int64)
        return dict(dx_nm=dx_nm, nx=cm.PERIOD_NM // dx_nm, nz=nz, z_nodes=z, k_src=k_src, k_mon=k_mon, plane_mat=mat,
                    layer_planes=np.flatnonzero(mat == 1), pml=PML_NM // dx_nm, m=dx_nm // 10,
                    k_slab=(int(round(-Z_LO_NM / dx_nm)), int(round((H_nm - Z_LO_NM) / dx_nm))))
    cm.grid_spec = grid_spec
    return grid_spec


def fit_poles(dx_nm, dt_cells, lam_lo=400.0, lam_hi=700.0, eps_inf_min=2.0, lam0_nm=(260.0, 200.0)):
    """(eps_inf, [(S_q, w0_q^2)], max |dn|) in grid units (time unit dx / c) of the explicit ADE at time step dt_cells,
    least squares in n over [lam_lo, lam_hi]. eps_inf >= eps_inf_min keeps the explicit pole coupling S W / eps_inf
    small enough for the leapfrog bound (with eps_inf ~ 1, as in the Sellmeier form, the scheme is unstable); two UV
    poles then reproduce the Sellmeier index to ~1e-4 over the visible."""
    from scipy.optimize import least_squares
    lam = np.linspace(lam_lo, lam_hi, 601)
    w = 2 * np.pi * dx_nm / lam
    Wd2 = (2 / dt_cells * np.sin(w * dt_cells / 2)) ** 2
    target = n_sellmeier(lam)

    def parts(x):
        coef = [(x[1 + 2 * q] ** 2, (2 * np.pi * dx_nm / (lam0_nm[q] * x[2 + 2 * q] ** 2)) ** 2) for q in range(2)]
        return eps_inf_min + x[0] ** 2, coef

    def model(x):
        ei, coef = parts(x)
        return ei + sum(S / (w2 - Wd2) for S, w2 in coef)

    best = None
    for s0 in (0.1, 0.3, 0.6):
        r = least_squares(lambda x: np.sqrt(np.clip(model(x), 1e-6, None)) - target, [0.3, s0, 1.0, s0, 1.0],
                          xtol=1e-15, ftol=1e-15, max_nfev=20000)
        err = float(np.abs(np.sqrt(np.clip(model(r.x), 1e-6, None)) - target).max())
        if best is None or err < best[1]:
            best = (r.x, err)
    ei, coef = parts(best[0])
    coef = [(float(S), float(w2)) for S, w2 in coef]
    assert all(math.sqrt(w2) * dt_cells < 2 for _, w2 in coef), "pole too fast for the time step"
    return float(ei), coef, best[1]


def eps_discrete(lam_nm, dx_nm, dt_cells, eps_inf, coef):
    w = 2 * np.pi * dx_nm / np.asarray(lam_nm, dtype=np.float64)
    Wd2 = (2 / dt_cells * np.sin(w * dt_cells / 2)) ** 2
    return eps_inf + sum(S / (w2 - Wd2) for S, w2 in coef)


# ----------------------------------------------------------------------------- reference grids (20, 10 nm)
def _raster10(rho, H_nm):
    """Density and background permittivity on 10 nm layers from Z_LO to Z_HI (rho: (Z, n, n) voxels of 20 nm)."""
    below, above = -Z_LO_NM // 10, (cm.Z_HI_NM - H_nm) // 10
    d = rho.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2)
    z = lambda m: torch.zeros(m, *d.shape[1:], device=rho.device, dtype=rho.dtype)
    d = torch.cat([z(below), d, z(above)], 0)
    bg = torch.cat([torch.full((below,), cm.EPS_SIO2), torch.ones(d.shape[0] - below)]).to(rho.device, rho.dtype)
    return d, bg


def _edge_means(a, r, comp):
    """Mean of a (L, M, M) 10 nm raster over the cells of every edge of a grid with r raster cells per cell: along the
    edge its r cells, across the edge the two cells that share the node line. Returns node / half-plane arrays."""
    L = a.shape[0]
    ap = torch.cat([a[:1], a, a[-1:]], 0)                        # replicate one layer below and above
    across = lambda t, dim: 0.5 * (t + torch.roll(t, 1, dim))     # cells {m - 1, m} at index m
    along = lambda t, dim: t.unfold(dim, r, r).mean(-1)           # cells [r i, r i + r)
    if comp == "x":
        t = along(across(across(ap, 1), 0), 2)[:, ::r]             # x along, y and z across
        return t[1:L + 2][::r]
    if comp == "y":
        t = along(across(across(ap, 2), 0), 1)[:, :, ::r]
        return t[1:L + 2][::r]
    t = across(across(ap[1:-1], 1), 2)[:, ::r, ::r]                # z along: layers [r k, r k + r)
    return along(t, 0)


def reference_edges(rho, dx_nm, H_nm, eps_inf_tio2):
    """Per-edge eps_inf (Ex, Ey on node planes, Ez on half planes) and pole weights W for a 20 or 10 nm grid."""
    r = dx_nm // 10
    d, bg = _raster10(rho, H_nm)
    bg3 = bg[:, None, None].expand_as(d)
    eps, W = [], []
    for comp in ("x", "y", "z"):
        w = _edge_means(d, r, comp)
        b = _edge_means(bg3, r, comp)
        W.append(w)
        eps.append(b + w * (eps_inf_tio2 - 1.0))
    return eps, W


def octants_diag(kx, ky, kz):
    """Octant tensors (P, 8, 6, N, N) whose K_loc is the diagonal (kx, ky on node planes, kz on half planes)."""
    P = kx.shape[0]
    zero = torch.zeros_like(kx)
    kz_up = torch.cat([kz, kz[-1:]], 0)                           # Ez(k) seen from node k going up
    kz_dn = torch.cat([kz[:1], kz], 0)                            # Ez(k-1) going down
    octs = []
    for o in range(8):
        bx, by, bz = o & 1, (o >> 1) & 1, (o >> 2) & 1
        xx = torch.roll(kx, bx, -1)                               # Ex(k, j, i - bx)
        yy = torch.roll(ky, by, -2)
        zz = kz_dn if bz else kz_up
        octs.append(torch.stack([xx, yy, zz, zero, zero, zero], 1))
    return torch.stack(octs, 1)


# ----------------------------------------------------------------------------- coarse classical (60 nm)
def coarse_classical(rho, H_nm, eps_inf_tio2, P):
    """Octant tensors (B, P, 8, 6, N, N) of eps_inf and per-edge pole weights (Wx, Wy, Wz) of the 60 nm grid.
    For every octant (30 nm cube, 3x3x3 cells of the 10 nm raster): mean eps, mean 1/eps and mean normal at the
    mid-band permittivity eps_ref, the subpixel-smoothed tensor eps_K and its slope B = f (I - nn) + <rho / eps^2> / <1/eps>^2 nn
    with respect to eps_TiO2; eps_inf_eff = eps_K + B (eps_inf_TiO2 - eps_ref) (positive definite, >= I up to the
    concavity of the harmonic mean), and the pole weight of an edge is the mean diagonal B over its 8 triplets.
    rho: (B, Z, n, n) voxels of 20 nm."""
    eps_ref = float(n_sellmeier(LAMBDA_REF_NM) ** 2)
    Bn = rho.shape[0]
    d = torch.stack([_raster10(r, H_nm)[0] for r in rho])                         # (B, L, M, M)
    bg = _raster10(rho[0], H_nm)[1][None, :, None, None]
    e = bg + d * (eps_ref - 1.0)
    from vol3d import _normals3
    gx, gy, gz = _normals3(d)                     # slab density: the substrate face never cuts an octant
    pool = lambda a: F.avg_pool3d(a[:, None], 3, 3)[:, 0]                          # (B, L/3, M/3, M/3) octant cells
    ea, ia, fa, qa = pool(e), pool(1 / e), pool(d), pool(d / e ** 2)
    nx, ny, nz = pool(gx), pool(gy), pool(gz)
    nn = (nx * nx + ny * ny + nz * nz).clamp_min(1e-24).sqrt()
    ok = nn > 1e-12
    nx, ny, nz = [torch.where(ok, v / nn, torch.zeros_like(v)) for v in (nx, ny, nz)]
    H_ = 1.0 / ia
    beta = qa / ia ** 2
    dE = eps_inf_tio2 - eps_ref
    nv = (nx, ny, nz)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    E6, B6 = [], []
    for a_, b_ in pairs:
        P_ = nv[a_] * nv[b_]
        I_ = 1.0 if a_ == b_ else 0.0
        eK = ea * (I_ - P_) + H_ * P_
        Bt = fa * (I_ - P_) + beta * P_
        E6.append(eK + Bt * dE)
        B6.append(Bt)
    E6, B6 = torch.stack(E6, 1), torch.stack(B6, 1)                               # (B, 6, L/3, M/3, M/3)
    # invert the eps_inf tensors -> Hodge octant tensors
    def mat(v):
        xx, yy, zz, xy, xz, yz = v.unbind(1)
        return torch.stack([torch.stack([xx, xy, xz], -1), torch.stack([xy, yy, yz], -1), torch.stack([xz, yz, zz], -1)], -2)
    Ki = torch.linalg.inv(mat(E6))
    K6 = torch.stack([Ki[..., 0, 0], Ki[..., 1, 1], Ki[..., 2, 2], Ki[..., 0, 1], Ki[..., 0, 2], Ki[..., 1, 2]], 1)
    # octant cells -> nodes: node (k, j, i) at 60 nm = octant-cell boundary (2k, 2j, 2i); octant o takes the cell
    # (2k - bz, 2j - by, 2i - bx) shifted to the node's positive side when b = 0
    L3 = K6.shape[2]
    zpad = lambda t: torch.cat([t[:, :, :1], t, t[:, :, -1:]], 2)                  # replicate in z
    K6p, B6p = zpad(K6), zpad(B6)
    octK, octB = [], []
    for o in range(8):
        bx, by, bz = o & 1, (o >> 1) & 1, (o >> 2) & 1
        sel = lambda t: torch.roll(t, (by, bx), (-2, -1))[:, :, (1 - bz)::2][:, :, :P, ::2, ::2]
        octK.append(sel(K6p))
        octB.append(sel(B6p))
    T = torch.stack(octK, 2).permute(0, 3, 2, 1, 4, 5)                             # (B, P, 8, 6, N, N)
    Bo = torch.stack(octB, 2).permute(0, 3, 2, 1, 4, 5)
    # per-edge pole weights: mean diagonal slope over the 8 triplets of each edge (as oct_diagonals)
    import yee3d_torch as yt
    Wx, Wy, Wz = yt.oct_diagonals(torch.cat([Bo[:, :, :, :3], torch.zeros_like(Bo[:, :, :, :3])], 3))
    return T, (Wx, Wy, Wz)


# ----------------------------------------------------------------------------- random structures
def _blur(x, sxy, sz):
    """Gaussian blur of (Z, n, n): periodic laterally, edge-replicated in z (sigmas in voxels)."""
    from vol3d import _gauss3
    pad = int(3 * sz) + 2
    xp = torch.cat([x[:1].expand(pad, -1, -1), x, x[-1:].expand(pad, -1, -1)], 0)
    return _gauss3(xp, sxy, sz)[pad:pad + x.shape[0]]


def random_tio2(seed: int, H_nm: int = 1200, n: int | None = None):
    """Random 20 nm voxel densities (H/20, n, n) in [0, 1], deterministic in the seed, and their description."""
    n = n or cm.PERIOD_NM // VOX_NM
    Z = H_nm // VOX_NM
    gen = torch.Generator().manual_seed(int(seed))
    u = lambda: float(torch.rand((), generator=gen))
    fam = ("field", "multilayer", "sidewall", "lattice")[int(torch.multinomial(torch.tensor([0.45, 0.2, 0.2, 0.15]), 1, generator=gen))]
    beta, binary = math.exp(u() * math.log(64)), u() < 0.5
    eta = 0.35 + 0.3 * u()
    meta = dict(family=fam, eta=eta, beta=beta, binary=binary)
    if fam == "field":
        lxy = math.exp(math.log(1.5) + u() * (math.log(12) - math.log(1.5)))        # 30 - 240 nm
        lz = math.exp(math.log(1.5) + u() * (math.log(30) - math.log(1.5)))         # 30 - 600 nm
        x = _blur(torch.randn(Z + 40, n, n, generator=gen), lxy, lz)[20:20 + Z]
        meta.update(ell_xy_nm=20 * lxy, ell_z_nm=20 * lz)
    elif fam == "multilayer":
        L = 2 + int(u() * 3)
        cuts = sorted(int(v) for v in torch.randperm(Z - 1, generator=gen)[:L - 1] + 1)
        edges = [0, *cuts, Z]
        x = torch.empty(Z, n, n)
        for a, b in zip(edges[:-1], edges[1:]):
            l2 = math.exp(math.log(1.5) + u() * (math.log(10) - math.log(1.5)))
            x[a:b] = cm._periodic_gauss(torch.randn(1, n, n, generator=gen), l2)[0]
        meta.update(layers_nm=[20 * (b - a) for a, b in zip(edges[:-1], edges[1:])])
    elif fam == "sidewall":
        l2 = math.exp(math.log(1.5) + u() * (math.log(10) - math.log(1.5)))
        x2 = cm._periodic_gauss(torch.randn(1, n, n, generator=gen), l2)[0]
        x2 = x2 / x2.std()
        taper = (u() - 0.5) * 1.2
        ang = u() * 2 * math.pi
        slant = (u() < 0.6) * u() * 0.8                                            # px per layer (up to ~39 deg)
        k = torch.arange(Z, dtype=torch.float32)
        kk = torch.fft.fftfreq(n) * 2 * math.pi
        X2 = torch.fft.fft2(x2)
        x = torch.stack([torch.fft.ifft2(X2 * torch.exp(-1j * (kk[:, None] * slant * float(m) * math.sin(ang)
                                                             + kk[None, :] * slant * float(m) * math.cos(ang)))).real
                         for m in k])
        x = x - taper * ((k + 0.5) / Z - 0.5)[:, None, None]
        meta.update(taper=taper, slant_px_per_layer=slant, slant_dir=ang)
    else:
        px, py = [LATTICE_PITCH_NM[int(u() * len(LATTICE_PITCH_NM))] // VOX_NM for _ in range(2)]
        c = torch.arange(n, dtype=torch.float32)
        X = (c[None, :] % px) - px / 2 + 0.5
        Y = (c[:, None] % py) - py / 2 + 0.5
        shape = int(u() * 3)
        a, b = (0.2 + 0.6 * u()) * px / 2, (0.2 + 0.6 * u()) * py / 2
        d = torch.hypot(X / a, Y / b) if shape == 0 else torch.maximum((X / a).abs(), (Y / b).abs()) if shape == 1 \
            else (X / a).abs() + (Y / b).abs()
        taper = (u() - 0.5) * 0.8
        zz = (torch.arange(Z) + 0.5) / Z - 0.5
        x = 1.0 - (d[None] - taper * zz[:, None, None])
        if u() < 0.4:
            x = -x
        binary = True
        meta.update(pitch_nm=[20 * px, 20 * py], shape=shape, taper=taper, binary=True)
    x = (x - x.mean()) / x.std().clamp_min(1e-6)
    x = torch.sigmoid(2.5 * x)
    rho = (x > eta).float() if binary else ((math.tanh(beta * eta) + torch.tanh(beta * (x - eta)))
                                            / (math.tanh(beta * eta) + math.tanh(beta * (1 - eta)))).clamp(0, 1)
    return rho, meta


# ----------------------------------------------------------------------------- coarse classical from voxels (memory-lean)
def _plus_minus(a, dim):
    """Octant means along one axis of 20 nm voxels for 60 nm nodes at voxel boundaries 3i: the + octant [60i, 60i+30]
    covers voxel 3i fully and half of 3i+1 (weights 2/3, 1/3), the - octant voxel 3i-1 fully and half of 3i-2.
    Periodic along dim. Returns (plus, minus) with the node index along dim."""
    p = (2 * a + torch.roll(a, -1, dim)) / 3
    m = (2 * torch.roll(a, 1, dim) + torch.roll(a, 2, dim)) / 3
    idx = torch.arange(0, a.shape[dim], 3, device=a.device)
    return p.index_select(dim, idx), m.index_select(dim, idx)


def _smoothed(rho, sigma):
    """Gaussian-smoothed density (sigma in voxels; periodic laterally, edge-replicated along z)."""
    from vol3d import _gauss3
    pad, Z = 3, rho.shape[1]
    rp = torch.cat([rho[:, :1].expand(-1, pad, -1, -1), rho, rho[:, -1:].expand(-1, pad, -1, -1)], 1)
    return torch.stack([_gauss3(r, sigma, sigma) for r in rp])[:, pad:pad + Z]


def coarse_classical_fast(rho, H_nm, eps_inf_tio2, P, sigma=0.5):
    """coarse_classical_vox with the per-octant work in one fused CUDA kernel (prep_cuda.classical, hand-written
    backward); same outputs (T, (Wx, Wy, Wz))."""
    import prep_cuda
    from engine import oct_diagonals
    eps_ref = float(n_sellmeier(LAMBDA_REF_NM) ** 2)
    T, Bd = prep_cuda.classical(rho, _smoothed(rho, sigma), P, cm.grid_spec(60)["k_slab"][0], eps_ref, eps_inf_tio2,
                                cm.EPS_SIO2)
    return T, oct_diagonals(Bd)


def coarse_classical_vox(rho, H_nm, eps_inf_tio2, P, sigma=0.5):
    """coarse_classical computed directly on the 20 nm voxels of the slab (no 10 nm raster, no background layers):
    exact octant means of eps, 1/eps, rho and rho/eps^2 (separable 2/3, 1/3 weights), mean normals of the
    Gaussian-smoothed density (sigma in voxels), subpixel-smoothed tensor and slope, embedded in the whole grid of P node
    planes (silica below the slab, air above). rho: (B, Z, n, n), Z = H / 20."""
    eps_ref = float(n_sellmeier(LAMBDA_REF_NM) ** 2)
    B_, Z, n, _ = rho.shape
    NS, N = Z // 3, n // 3
    k0 = cm.grid_spec(60)["k_slab"][0]
    e = 1.0 + rho * (eps_ref - 1.0)
    sm = _smoothed(rho, sigma)
    gx = 0.5 * (torch.roll(sm, -1, -1) - torch.roll(sm, 1, -1))
    gy = 0.5 * (torch.roll(sm, -1, -2) - torch.roll(sm, 1, -2))
    sz = torch.cat([sm[:, :1], sm, sm[:, -1:]], 1)
    gz = 0.5 * (sz[:, 2:] - sz[:, :-2])
    fields = (e, 1 / e, rho, rho / e ** 2, gx, gy, gz)                      # quantities averaged over octants
    # along z the slab nodes are kz = 0..NS; + octant of node kz: layers 3kz, 3kz+1 (kz < NS); - octant: 3kz-1, 3kz-2
    def zpm(a):
        zp = (2 * a[:, 0::3] + a[:, 1::3]) / 3                                      # nodes 0..NS-1, up
        zm = (2 * a[:, 2::3] + a[:, 1::3]) / 3                                      # nodes 1..NS, down
        return zp, zm
    octs = {}
    for o in range(8):
        bx, by, bz = o & 1, (o >> 1) & 1, (o >> 2) & 1
        vals = []
        for a in fields:
            ax = _plus_minus(a, -1)[bx]
            ay = _plus_minus(ax, -2)[by]
            vals.append(zpm(ay)[bz])                                                # (B, NS, N, N)
        octs[o] = vals
    eK_all, B_all = {}, {}
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    Tn = torch.zeros(B_, P, 8, 6, N, N, device=rho.device, dtype=rho.dtype)
    Bn = torch.zeros(B_, P, 8, 6, N, N, device=rho.device, dtype=rho.dtype)
    Tn[:, :, :, :3] = torch.where(torch.arange(P, device=rho.device) < k0 + NS // 2, 1 / cm.EPS_SIO2, 1.0).view(1, P, 1, 1, 1, 1)
    for o in range(8):
        bz = (o >> 2) & 1
        ea, ia, fa, qa, nx, ny, nz = octs[o]
        nn = (nx * nx + ny * ny + nz * nz).clamp_min(1e-24).sqrt()
        ok = nn > 1e-12
        nv = [torch.where(ok, v / nn, torch.zeros_like(v)) for v in (nx, ny, nz)]
        H_, beta, dE = 1.0 / ia, qa / ia ** 2, eps_inf_tio2 - eps_ref
        E6, B6 = [], []
        for a_, b_ in pairs:
            P_ = nv[a_] * nv[b_]
            I_ = 1.0 if a_ == b_ else 0.0
            Bt = fa * (I_ - P_) + beta * P_
            E6.append(ea * (I_ - P_) + H_ * P_ + Bt * dE)
            B6.append(Bt)
        E6, B6 = torch.stack(E6, -1), torch.stack(B6, -1)                          # (B, NS, N, N, 6)
        xx, yy, zz, xy, xz, yz = E6.unbind(-1)
        M_ = torch.stack([torch.stack([xx, xy, xz], -1), torch.stack([xy, yy, yz], -1), torch.stack([xz, yz, zz], -1)], -2)
        Ki = torch.linalg.inv(M_)
        K6 = torch.stack([Ki[..., 0, 0], Ki[..., 1, 1], Ki[..., 2, 2], Ki[..., 0, 1], Ki[..., 0, 2], Ki[..., 1, 2]], 2)
        planes = slice(k0, k0 + NS) if bz == 0 else slice(k0 + 1, k0 + NS + 1)     # up: nodes 0..NS-1, down: 1..NS
        Tn[:, planes, o] = K6
        Bn[:, planes, o] = B6.permute(0, 1, 4, 2, 3)
    # octants outside the slab: below node k0 silica (down octant of k0 too), above node k0+NS air (up octant too)
    Tn[:, k0, 4:, :3] = 1 / cm.EPS_SIO2
    Tn[:, k0 + NS, :4, :3] = 1.0
    import yee3d_torch as yt
    Wx, Wy, Wz = yt.oct_diagonals(torch.cat([Bn[:, :, :, :3], torch.zeros_like(Bn[:, :, :, :3])], 3))
    return Tn, (Wx, Wy, Wz)


def node_window_volume(rho, net0, nnet):
    """(B, 1, 3 nnet + 1, n + 3, n + 3): the normalized permittivity volume whose stride-3 4x4x4 windows are those of
    node_windows_vox (window of node (kz, J, I) at [3 kz, 3 J, 3 I] of this volume)."""
    eps_ref = float(n_sellmeier(LAMBDA_REF_NM) ** 2)
    B_, Z, ny, n = rho.shape
    k0 = cm.grid_spec(60)["k_slab"][0]
    first = 3 * (net0 - k0) - 2
    last = 3 * (net0 + nnet - 1 - k0) + 2
    below, above = max(-first, 0), max(last - Z, 0)
    fs = (cm.EPS_SIO2 - 1) / (eps_ref - 1)
    f = torch.cat([torch.full((B_, below, ny, n), fs, device=rho.device, dtype=rho.dtype), rho,
                   torch.zeros(B_, above, ny, n, device=rho.device, dtype=rho.dtype)], 1)[:, first + below:last + below]
    return F.pad(f[:, None], (2, 1, 2, 1, 0, 0), mode="circular")


def node_windows_vox(rho, net0, nnet):
    """(B, 64, nnet, N, N): the 4x4x4 voxel window (+-40 nm) of the normalized permittivity at eps_ref around every
    node of the planes net0 .. net0 + nnet - 1 (silica below the slab, air above)."""
    eps_ref = float(n_sellmeier(LAMBDA_REF_NM) ** 2)
    B_, Z, n, _ = rho.shape
    k0 = cm.grid_spec(60)["k_slab"][0]
    f = rho                                                                         # (eps - 1) / (eps_ref - 1)
    first = 3 * (net0 - k0) - 2                                                     # first voxel layer of the windows
    last = 3 * (net0 + nnet - 1 - k0) + 2                                           # one past the last
    below, above = max(-first, 0), max(last - Z, 0)
    fs = (cm.EPS_SIO2 - 1) / (eps_ref - 1)
    f = torch.cat([torch.full((B_, below, n, n), fs, device=rho.device, dtype=rho.dtype), f,
                   torch.zeros(B_, above, n, n, device=rho.device, dtype=rho.dtype)], 1)
    f = f[:, first + below:last + below]
    f = torch.roll(f, (2, 2), (-2, -1))
    f = torch.cat([f, f[..., :1]], -1)
    f = torch.cat([f, f[..., :1, :]], -2)
    w = f.unfold(1, 4, 3).unfold(2, 4, 3).unfold(3, 4, 3)                           # (B, nnet, N, N, 4z, 4y, 4x)
    return w.permute(0, 4, 5, 6, 1, 2, 3).reshape(B_, 64, nnet, n // 3, n // 3)
