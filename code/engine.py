"""Select the Maxwell engine explicitly. Paper reproduction can pin the reference."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import common as cm

__all__ = ["ENGINE", "cu", "schedule", "paper_data", "oct_diagonals"]

ENGINE = os.environ.get("SPLG_ENGINE", "torchfdtd")
if ENGINE == "reference":
    import cuda_yee as cu
    from yee3d_torch import oct_diagonals
elif ENGINE == "torchfdtd":
    try:
        from torchfdtd.hodge import cuda as cu
        from torchfdtd.hodge.metrics import oct_diagonals
    except ImportError as error:
        raise ImportError(
            "Install the Hodge branch of TorchFDTD (docs/MIGRATION.md), "
            "or select SPLG_ENGINE=reference to reproduce the paper."
        ) from error
else:
    raise ValueError("SPLG_ENGINE must be torchfdtd or reference")


def _paper_stencil(dx, dt, coefficients):
    if coefficients == ((0.0,) * 6,) * 2:
        return True
    if dx == 60 and dt in (0.25, 0.30, 0.35, 0.38):
        path = Path(__file__).parent / "general" / f"k0n0_60_{dt}.json"
        row = json.loads(path.read_text(encoding="utf8"))
        if coefficients == (tuple(row["k0"]), tuple(row["n0"])):
            return True
    for name in ("k0n0_coarse_sin", "k0n0_coarse_tio2", "k0n0_fine_sin"):
        table = json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf8"))
        row = table.get(str(dx))
        if row is not None and row["dt"] == dt and coefficients == (tuple(row["k0"]), tuple(row["n0"])):
            return True
    return False


def schedule(dx, fit, device, dtype, waveform, *, tapered=False, n_lat=None):
    """Build a fixed paper schedule. Keep the original order of rounding and tapering."""
    if ENGINE != "torchfdtd":
        raise RuntimeError("The integrated schedule requires SPLG_ENGINE=torchfdtd")
    from torchfdtd.hodge import Fit, HodgeGrid, GENERAL

    spec = cm.grid_spec(dx)
    # The study masks unresolved wavelengths separately per sample. This is a
    # low-level replay envelope, not an accuracy claim for the whole DFT band.
    dt = fit["dt"]
    coefficients = (tuple(fit["k0"]), tuple(fit["n0"]))
    if coefficients == (GENERAL.k0, GENERAL.n0):
        pair = GENERAL
    elif "calibration" in fit:
        pair = Fit(**fit["calibration"])
        if coefficients != (pair.k0, pair.n0):
            raise ValueError("Stencil coefficients do not match the supplied calibration")
    else:
        # Published legacy files do not all record a validity domain.
        # Admit only the vacuum schedule here. Validate dispersive material
        # and in-medium resolution in each study, never infer them from S.
        if not _paper_stencil(dx, dt, coefficients):
            raise ValueError("Unknown study fit for this grid. Supply a calibration from general/refit.py.")
        pair = Fit(*coefficients, dt, 1.0, 400 / dx, 400 / dx)
    n = spec["nx"] if n_lat is None else n_lat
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
        pml_profile="symmetric",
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


def paper_data(dx, fit, device, dtype=torch.float32, *, n_lat=None):
    """Normal-incidence 400–700 nm sheet for training and reference-data scripts."""
    if ENGINE == "reference":
        import yee3d_torch as yt

        return yt.Simulation(yt.Grid(dx, fit["dt"], n_lat), device, dtype)
    from torchfdtd import Source
    from torchfdtd.waveforms import source_time_signal

    source = Source(
        name="plane",
        kind="plane",
        injection="soft",
        normal="z",
        direction="+",
        center=(0, 0, 0),
        size=(1, 1, 0),
        component="Ex",
        pulse="broadband",
        time_definition="wavelength",
        wavelength_start=0.40,
        wavelength_stop=0.70,
    )
    return schedule(dx, fit, device, dtype, lambda t: source_time_signal(source, t), n_lat=n_lat)
