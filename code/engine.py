"""Select the Maxwell engine explicitly. Paper reproduction can pin the reference."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import torch

import common as cm

__all__ = ["ENGINE", "cu", "schedule"]

ENGINE = os.environ.get("SPLG_ENGINE", "torchfdtd")
if ENGINE == "reference":
    import cuda_yee as cu
elif ENGINE == "torchfdtd":
    try:
        from torchfdtd.hodge import cuda as cu
    except ImportError as error:
        raise ImportError(
            "Install the Hodge branch of TorchFDTD (docs/MIGRATION.md), "
            "or select SPLG_ENGINE=reference to reproduce the paper."
        ) from error
else:
    raise ValueError("SPLG_ENGINE must be torchfdtd or reference")


def schedule(dx, fit, device, dtype, waveform, *, tapered=False):
    """Build a fixed paper schedule. Keep the original order of rounding and tapering."""
    if ENGINE != "torchfdtd":
        raise RuntimeError("The integrated schedule requires SPLG_ENGINE=torchfdtd")
    from torchfdtd.hodge import Fit, HodgeGrid

    spec = cm.grid_spec(dx)
    # The study masks unresolved wavelengths separately per sample. This is a
    # low-level replay envelope, not an accuracy claim for the whole DFT band.
    dt = fit["dt"]
    pair = Fit(fit["k0"], fit["n0"], dt, 3.5 if dx == 60 else 2.1, 400 / dx, 1.0)
    n = spec["nx"]
    dt_s = dt * dx * 1e-9 / cm.C0
    steps = round(cm.T_PHYS_S / dt_s)
    grid = HodgeGrid(
        (n, n, spec["nz"]),
        dx / 1000,
        steps,
        spec["k_src"],
        spec["k_mon"],
        tuple(v / 1000 for v in cm.LAMBDAS_NM),
        spec["pml"],
        dt,
        pair,
    )
    times = (np.arange(steps) + 1) * dt_s
    phase = 2 * np.pi * cm.frequencies_hz()[None, :] * times[:, None]
    dft = torch.tensor(np.stack([np.cos(phase), np.sin(phase)], -1) * dt_s * 1e15, device=device, dtype=dtype)
    if tapered:
        x = (np.arange(steps) + 1) / steps
        taper = np.where(x < 0.6, 1.0, 0.5 * (1 + np.cos(np.pi * (x - 0.6) / 0.4)))
        dft = dft * torch.tensor(taper, device=device, dtype=dtype)[:, None, None]
    g = SimpleNamespace(n=n, nz=grid.nz, steps=steps, courant=dt, dt_s=dt_s, spec=spec, dx_nm=dx)
    return SimpleNamespace(
        g=g,
        device=device,
        dtype=dtype,
        cpml=grid.cpml(device, dtype),
        wave=torch.tensor(waveform(times), device=device, dtype=dtype),
        dft=dft,
    )
