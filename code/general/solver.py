"""Paper geometry, material preparation and diffraction readout around TorchFDTD.

SPLG_ENGINE=reference selects the original solver in reference_solver.py.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import common as cm  # noqa: E402
from engine import ENGINE, cu as cu, oct_diagonals, schedule  # noqa: E402
import metrics as mt  # noqa: E402
import prep_cuda  # noqa: E402
import tio2  # noqa: E402

VOX = 20
KEEP = 6
GH = 2  # ghost cells of the Bloch faces (radius of the stencils)
PML, GAP = 480, 480  # absorbing layer; source / monitor to device
LAM = 1 / np.linspace(1 / 1700.0, 1 / 410.0, 40)  # nm, uniform in frequency
MIN_PPW = 3.5  # coarse cells per wavelength in the densest medium


def install(H_nm=1200, T_fs=100.0, period_nm=1800, lam=LAM):
    """Domain z in [-1080, H + 1080], device in [0, H], source at -480, monitor at H + 480."""
    cm.PERIOD_NM, cm.LAYER_NM, cm.T_PHYS_S = period_nm, H_nm, T_fs * 1e-15
    cm.LAMBDAS_NM = tuple(float(v) for v in lam)
    cm.Z_LO_NM, cm.Z_HI_NM = -(PML + 120 + GAP), H_nm + PML + 120 + GAP
    cm.SRC_Z_NM, cm.MON_Z_NM = -GAP, H_nm + GAP
    assert H_nm % 60 == 0 and period_nm % 60 == 0

    def grid_spec(dx):
        nz = (cm.Z_HI_NM - cm.Z_LO_NM) // dx
        z = cm.Z_LO_NM + dx * np.arange(nz + 1)
        at = lambda v: int(round((v - cm.Z_LO_NM) / dx))
        return dict(
            dx_nm=dx,
            nx=cm.PERIOD_NM // dx,
            nz=nz,
            z_nodes=z,
            k_src=at(cm.SRC_Z_NM),
            k_mon=at(cm.MON_Z_NM),
            pml=PML // dx,
            m=dx // 10,
            plane_mat=np.ones(nz + 1, int),
            layer_planes=np.arange(nz + 1),
            k_slab=(at(0), at(H_nm)),
        )

    cm.grid_spec = grid_spec


def pulse(t_s):
    """Gaussian pulse covering the wavelengths of common (amplitude exp(-1.5) at the band edges)."""
    f = 1e9 / np.array(cm.LAMBDAS_NM) * cm.C0
    f0, hw = 0.5 * (f.max() + f.min()), max(0.5 * (f.max() - f.min()), 0.12 * f.max())
    tau = math.sqrt(1.5) / (math.pi * hw)
    return np.exp(-(((t_s - 4 * tau) / tau) ** 2)) * np.cos(2 * np.pi * f0 * (t_s - 4 * tau))


if ENGINE == "reference":
    from reference_solver import Solver
else:
    from torchfdtd.hodge.profiles import ProfiledCUDA

    class Solver(ProfiledCUDA):
        """TorchFDTD Maxwell propagation with the paper's transverse profiles."""

        def __init__(self, dx_nm, sponge_nm=0, dtype=torch.float32, device="cuda", chunk=32, stencils=None):
            # Preserve the reference default for experiments without an explicit fit.
            # General training passes general/k0n0_60_0.42.json explicitly.
            path = CODE / ("k0n0_coarse_sin.json" if dx_nm == 60 else "k0n0_fine_sin.json")
            if dx_nm == 60 and stencils is None:
                warnings.warn(
                    "Replaying the legacy SiN stencil. Pass stencils from "
                    "general/k0n0_60_0.42.json for general dielectrics.",
                    UserWarning,
                    stacklevel=2,
                )
            f = json.loads(path.read_text())[str(dx_nm)] if stencils is None else stencils
            sim = schedule(dx_nm, f, device, dtype, pulse, tapered=True)
            super().__init__(sim, f["k0"], f["n0"], chunk, dx=dx_nm, sponge=sponge_nm)
            self.fit = f
            self._e_ref = None
            self._ref_index = None

        def run_reference(self, eps, prof):
            """Voxels eps (Z, n, n) on the 20 or 10 nm grid, exact tangential averages."""
            e = eps.to(self.dev, self.dtype)
            for d in range(3):
                e = e.repeat_interleave(2, d)
            k = [1 / tio2._edge_means(e, self.dx // 10, c)[None] for c in "xyz"]
            with torch.no_grad():
                return self._solve(*[v.sqrt() for v in k], None, prof)

        def e_ref(self, n_ref=cm.N_SIO2):
            """Silica normalization without changing a pending Bloch adjoint."""
            if self._e_ref is None or self._ref_index != n_ref:
                one = torch.zeros(1, 2, self.n, self.n, device=self.dev, dtype=self.dtype)
                one[:, 0] = 1

                def z(p):
                    return torch.full((1, p, self.n, self.n), 1 / n_ref, device=self.dev, dtype=self.dtype)

                P, damp, theta = self.g.nz + 1, self.damp, self.theta
                try:
                    self.damp = None
                    self.set_bloch(None)
                    with torch.no_grad():
                        self._e_ref = self._solve(z(P), z(P), z(P - 1), None, one)[0, :, 0].mean((-1, -2))
                        self._ref_index = n_ref
                finally:
                    self.damp = damp
                    self.set_bloch(theta)
            return self._e_ref

        def orders(self, E):
            """Diffraction orders (with Bloch faces: of wavevector k + G)."""
            if self.theta is not None:
                E = E * self.bloch_phase()[:, None].conj().to(E.dtype)
            o = mt.orders_native(E, self.dx) / self.e_ref()[None, :, None, None, None]
            return mt.crop_orders(o, 2 * KEEP + 1) if self.n > 2 * KEEP else o


def octants(eps, P):
    """Octant tensors (anisotropic subpixel smoothing) (B, P, 8, 6, N, N) of permittivity voxels eps (B, 3 (P - 1), ny, n) on the 60 nm grid."""
    T = prep_cuda.classical(eps - 1, tio2._smoothed(eps, 0.5), P, 0, 2.0, 2.0, 1.0)[0]
    lo, hi = T[:, :1], T[:, -1:]  # octants beyond the end planes: continue the medium
    return torch.cat(
        [torch.cat([lo[:, :, :4], lo[:, :, :4]], 2), T[:, 1:-1], torch.cat([hi[:, :, 4:], hi[:, :, 4:]], 2)],
        1,
    )


def edge_kottke(eps):
    """Inverse permittivity of every 60 nm edge from the cell centred on it (anisotropic subpixel smoothing, diagonal entry)."""
    sm = F.pad(tio2._smoothed(eps, 0.5)[:, None], (0, 0, 0, 0, 1, 1), mode="replicate")[:, 0]
    c = sm[:, 1:-1]
    g = [
        0.5 * (c.roll(-1, 3) - c.roll(1, 3)),
        0.5 * (c.roll(-1, 2) - c.roll(1, 2)),
        0.5 * (sm[:, 2:] - sm[:, :-2]),
    ]
    f = torch.stack([eps, 1 / eps, *g], 1)
    f = F.pad(F.pad(f, (2, 2, 2, 2, 0, 0), mode="circular"), (0, 0, 0, 0, 2, 3), mode="replicate")
    al, ac = (
        eps.new_tensor([0.0, 0, 1, 1, 1]) / 3,
        eps.new_tensor([0.5, 1, 1, 0.5, 0]) / 3,
    )  # voxels -2..2 of node 3i
    out = []
    for c in range(3):
        w = [al if a == c else ac for a in range(3)]  # x, y, z weights
        k = (w[2][:, None, None] * w[1][None, :, None] * w[0][None, None, :])[None, None].expand(
            5, 1, 5, 5, 5
        )
        v = f if c < 2 else f[:, :, :-3]  # Ez: half planes only
        m = F.conv3d(v, k, stride=3, groups=5)
        nn = m[:, 2:].square().sum(1)
        n2 = torch.where(nn > 1e-20, m[:, 2 + c].square() / nn.clamp_min(1e-20), torch.zeros_like(nn))
        out.append(n2 * m[:, 1] + (1 - n2) / m[:, 0])
    return out


def classical(eps, P):
    """Octant tensors rescaled by a congruence (positive definite) so that the assembled diagonal of every edge is the
    smoothed value of its own cell: second order at interfaces on node planes, where the octants alone average 1 / eps."""
    T = octants(eps, P)
    ax, ay, az = [(a / b).sqrt() for a, b in zip(edge_kottke(eps), oct_diagonals(T))]
    X, Y = (ax, ax.roll(1, 3)), (ay, ay.roll(1, 2))
    Z = (torch.cat([az, az[:, -1:]], 1), torch.cat([az[:, :1], az], 1))
    A = torch.stack(
        [
            torch.stack(
                [
                    X[o & 1] ** 2,
                    Y[o >> 1 & 1] ** 2,
                    Z[o >> 2] ** 2,
                    X[o & 1] * Y[o >> 1 & 1],
                    X[o & 1] * Z[o >> 2],
                    Y[o >> 1 & 1] * Z[o >> 2],
                ],
                2,
            )
            for o in range(8)
        ],
        2,
    )
    T = (T * A).contiguous()
    return prep_cuda.corrected(T, torch.zeros_like(T))  # eigenvalues capped at vacuum


def rel_error(o, t, n_hi):
    """Relative error (B, F) over the orders propagating in air and the validity mask of the wavelengths (B, F)."""
    lam = torch.tensor(cm.LAMBDAS_NM, device=o.device)
    m = mt.crop_orders(
        torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 60, cm.LAMBDAS_NM)), 2 * KEEP + 1
    ).numpy()
    return mt.rel_error(o, t, m), lam[None] >= MIN_PPW * 60 * torch.as_tensor(n_hi, device=o.device)[:, None]
