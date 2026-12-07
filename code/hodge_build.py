"""Layer Hodge tensors T_layer (B, 4 quads, 4 comps [xx, xy, yy, zz], N, N) for the classical schemes."""
from __future__ import annotations

import torch

import common as cm
from yee3d_torch import xm, ym


def from_edge_diagonals(exx, eyy, ezz):
    """Diagonal Hodge reproducing per-edge permittivities exactly (TorchFDTD diagonal convention).
    exx at Ex (j, i+1/2), eyy at Ey (j+1/2, i), ezz at node (j, i); all (B, N, N)."""
    ix, iy, iz = 1 / exx, 1 / eyy, 1 / ezz
    xx = torch.stack([ix, xm(ix), ix, xm(ix)], 1)        # q: (+x,+y), (-x,+y), (+x,-y), (-x,-y)
    yy = torch.stack([iy, iy, ym(iy), ym(iy)], 1)
    zz = iz[:, None].expand(-1, 4, -1, -1)
    return torch.stack([xx, torch.zeros_like(xx), yy, zz], 2)


def diagonal_subpixel(rho, m):
    return from_edge_diagonals(*cm.diagonal_layer_eps(rho, m))


def staircase(rho, m):
    """Point sampling of the raster at the Yee positions (Ex at ((i+1/2)m, j m) px, Ey, Ez likewise)."""
    e = cm.eps_raster(rho)
    h = m // 2
    exx = e[:, ::m, h::m]       # row j*m (first px above the edge line), column (i+1/2) m
    eyy = e[:, h::m, ::m]
    ezz = e[:, ::m, ::m]
    return from_edge_diagonals(exx, eyy, ezz)


def full_subpixel(rho, m):
    """Full in-plane tensor per quadrant (symmetric triplet scheme)."""
    return cm.octant_layer_tensors(rho, m)
