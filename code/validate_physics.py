"""Absolute scattering checks and B/C agreement, independent of learned weights.

From the repository root, run
    python code/validate_physics.py --output physics.json
All distances are micrometres except where suffixed with _nm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import common as cm
import cuda_yee as original
import sin
from general.rcwa1d import orders
from splg.api import M, SIN
from torchfdtd.hodge import HodgeGrid, HodgeSimulation, Metric, Lorentz, classical

WAVELENGTHS = (0.520, 0.580, 0.650)
DX = 0.06


def transfer(lam, n_in, n_out, layers):
    """Normal-incidence complex r,t at the two interfaces, exp(-i omega t)."""
    e, h = 1.0 + 0j, n_out + 0j
    for n, d in reversed(layers):
        phase = (2 * np.pi / lam) * n * d
        c, s = np.cos(phase), -1j * np.sin(phase)
        e, h = c * e + s * h / n, c * h + s * n * e
    return (n_in * e - h) / (n_in * e + h), 2 * n_in / (n_in * e + h)


def pulse(grid, dtype):
    # The slowly varying envelope covers the three sampled frequencies.
    t = torch.arange(grid.steps, device="cuda", dtype=torch.double) - 68 * DX / grid.dx
    phase = t * 2 * torch.pi * grid.courant * grid.dx / 0.580
    return (phase.cos() * (-(t / 16 * grid.dx / DX).square()).exp()).to(dtype)


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(1e-30, np.linalg.norm(b)))


def compare(grid, t, poles=None):
    """Use identical input material, drive, CPML and monitor weights in both engines."""
    sim = HodgeSimulation(grid, pulse(grid, t.dtype), polarization="y", engine="cuda")
    metric = Metric(2.1 if poles is not None else 2.0, octants=t)
    c = sim.run(metric=metric, poles=poles)
    ref = original.CudaYee(sim.schedule(), grid.fit.k0, grid.fit.n0)
    if poles is not None:
        ref.set_poles(poles.coefficients, poles.m)
    b = original.run(ref, t, pol="y", W=None if poles is None else poles.weights)
    diff = float((c - b).norm() / b.norm())
    if not diff <= (1e-5 if t.dtype == torch.float32 else 2e-12):
        raise RuntimeError(f"Field mismatch {diff:g}")
    return c[:, :, 1].cpu().numpy(), diff


def scattering(dtype, refine):
    # Batch 0 is the incident-only reference, 1 is a single interface,
    # 2 is a three-layer stack, and 3 is a lamellar grating.
    n, nz, ks, kr, z0, kt = (k * refine for k in (12, 72, 16, 23, 30, 49))
    dx = 0.06 / refine
    eps = torch.ones((4, 3 * nz, 3 * n, 3 * n), device="cuda", dtype=dtype)
    eps[1, 3 * z0 :] = 1.45**2
    layers = [(1.45, 3 * refine), (2.0, 4 * refine), (1.45, 3 * refine)]
    z1 = z0
    for index, length in layers:
        eps[2, 3 * z1 : 3 * (z1 + length)] = index**2
        z1 += length
    for sl in (slice(0, 9 * refine), slice(-9 * refine, None)):
        eps[3, 3 * z0 : 3 * (z0 + 4 * refine), :, sl] = 1.7**2
    t = classical(eps)

    def read(k):
        grid = HodgeGrid(
            (n, n, nz), dx, 700 * refine, ks, k, WAVELENGTHS, pml=12 * refine, pml_profile="symmetric"
        )
        return compare(grid, t)

    r, err_r = read(kr)
    y, err_t = read(kt)
    lam = np.array(WAVELENGTHS)
    k0 = 2 * np.pi / lam
    # E_y is on an x node. De-embed the incident and outgoing buffer paths.
    r = r.mean((-1, -2))
    r = (r[1:] / r[0] - 1) * np.exp(-2j * k0 * (z0 - kr) * dx)
    a = y.mean((-1, -2))
    fresnel_t = a[1] / a[0] * np.exp(-1j * k0 * 0.45 * (kt - z0) * dx)
    slab_t = a[2] / a[0] * np.exp(1j * k0 * (z1 - z0) * dx)
    r1, t1 = transfer(lam, 1.0, 1.45, [])
    r2, t2 = transfer(lam, 1.0, 1.0, [(n, m * dx) for n, m in layers])
    target, model = [], []
    for f, wavelength in enumerate(lam):
        m, tr, balance = orders(wavelength, 0, n * dx, 0.36, 0.24, 1.7, 1, 1, 1, "s", M=40)
        if abs(balance - 1) > 1e-8:
            raise RuntimeError("RCWA order balance failed")
        radiating = np.abs(m) * wavelength < n * dx
        kz = np.sqrt(k0[f] ** 2 - (2 * np.pi * m[radiating] / (n * dx)) ** 2)
        spectrum = np.fft.fft(y[3, f].mean(0)) / n
        orders_out = spectrum[m[radiating] % n] / a[0, f]
        orders_out *= np.exp(1j * dx * (k0[f] * (kt - z0) - kz * (kt - z0 - 4 * refine)))
        target.append(tr[radiating])
        model.append(orders_out)
    return dict(
        compare_reflection_plane=err_r,
        compare_transmission_plane=err_t,
        fresnel_r_max_abs=float(np.max(abs(r[0] - r1))),
        fresnel_t_max_abs=float(np.max(abs(fresnel_t - t1))),
        fresnel_balance_max_abs=float(np.max(abs(abs(r[0]) ** 2 + 1.45 * abs(fresnel_t) ** 2 - 1))),
        tmm_r_max_abs=float(np.max(abs(r[1] - r2))),
        tmm_t_relative_l2=relative(slab_t, t2),
        rcwa_t_relative_l2=relative(np.array(model), np.array(target)),
        rcwa_relative_per_wavelength=[relative(u, v) for u, v in zip(model, target)],
    )


def sin_multilayer(dtype):
    sin.install(960, 80.0, 600)
    cm.PERIOD_NM = 360
    cm.LAMBDAS_NM = tuple(1000 * v for v in WAVELENGTHS)
    spec = cm.grid_spec(60)
    n, nz = spec["nx"], spec["nz"]
    grid = HodgeGrid(
        (n, n, nz), DX, 960, spec["k_src"], spec["k_mon"], WAVELENGTHS,
        spec["pml"], SIN.courant, SIN, pml_profile="symmetric",
    )
    rho = torch.zeros(2, 48, n * 3, n * 3, device="cuda", dtype=dtype)
    rho[1, :12] = rho[1, 24:36] = 1
    ei, coef, _ = sin.fit_poles(60, grid.courant)
    t, w = sin.coarse_classical_fast(rho, ei, nz + 1)
    # A homogeneous silica reference including the cladding and detector.
    t[0] = 0
    t[0, :, :, :3] = 1 / cm.EPS_SIO2
    for weight in w:
        weight[0] = 0
    y, error = compare(grid, t, Lorentz(tuple(coef), tuple(w), M))
    a = y.mean((-1, -2))
    lam = np.array(WAVELENGTHS)
    ns = cm.N_SIO2
    layers = [(sin.n_sin(lam * 1000), 0.24), (ns, 0.24)] * 2 + [(ns, 0.60)]
    _, tr = transfer(lam, ns, 1.0, layers)
    z = cm.MON_Z_NM / 1000
    expected = tr * np.exp(2j * np.pi / lam * (z - 1.56 - ns * z))
    return dict(compare_sin_plane=error, sin_tmm_relative_l2=relative(a[1] / a[0], expected))


@torch.no_grad()
def validate(dtype):
    coarse, refined = scattering(dtype, 1), scattering(dtype, 2)
    film = sin_multilayer(dtype)
    limits = {
        "fresnel_r_max_abs": 0.02,
        "fresnel_t_max_abs": 0.025,
        "fresnel_balance_max_abs": 0.02,
        "tmm_r_max_abs": 0.06,
        "tmm_t_relative_l2": 0.04,
        "rcwa_t_relative_l2": 0.025,
    }
    for name, limit in limits.items():
        if not refined[name] < min(coarse[name], limit):
            raise RuntimeError(f"{name} did not converge: {coarse[name]}, {refined[name]}")
    if not film["sin_tmm_relative_l2"] < 0.09:
        raise RuntimeError("Dispersive film differs from Sellmeier TMM")
    return dict(dtype=str(dtype), coarse_60nm=coarse, refined_30nm=refined, sin_60nm=film)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for kind in (torch.float32, torch.float64):
        row = validate(kind)
        print(row, flush=True)
        results.append(row)
    data = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        wavelengths_um=WAVELENGTHS,
        results=results,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n")
