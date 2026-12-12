"""SiN dispersion and window normalization shared with training."""

import math
import numpy as np
import torch
import torch.nn.functional as F

LUKE2015 = ((3.0249, 0.1353406**2), (40314.0, 1239.842**2))  # (B, C [um^2])
LAMBDA_REF_NM = 540.0
EPS_SIO2 = 1.444**2


def n_sin(lam_nm):
    L2 = (np.asarray(lam_nm, dtype=np.float64) * 1e-3) ** 2
    return np.sqrt(1 + sum(B * L2 / (L2 - C) for B, C in LUKE2015))


def eps_ref():
    return float(n_sin(LAMBDA_REF_NM) ** 2)


def fit_poles(
    dx_nm, dt_cells, npoles=2, lam_lo=400.0, lam_hi=700.0, eps_inf_min=2.0, lam0_nm=(140.0, 1.24e6)
):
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
        coef = [
            (x[1 + 2 * q] ** 2, (2 * np.pi * dx_nm / (lam0_nm[q] * x[2 + 2 * q] ** 2)) ** 2)
            for q in range(npoles)
        ]
        return eps_inf_min + x[0] ** 2, coef

    def model(x):
        ei, coef = parts(x)
        return ei + sum(S / (w2 - Wd2) for S, w2 in coef)

    best = None
    for s0 in (0.1, 0.3, 0.6, 1.0):
        x0 = [0.3] + [s0, 1.0] * npoles
        r = least_squares(
            lambda x: np.sqrt(np.clip(model(x), 1e-6, None)) - target,
            x0,
            xtol=1e-15,
            ftol=1e-15,
            max_nfev=20000,
        )
        err = float(np.abs(np.sqrt(np.clip(model(r.x), 1e-6, None)) - target).max())
        if best is None or err < best[1]:
            best = (r.x, err)
    ei, coef = parts(best[0])
    coef = [(float(S), float(w2)) for S, w2 in coef]
    assert all(math.sqrt(w2) * dt_cells < 2 for _, w2 in coef), "pole too fast for the time step"
    return float(ei), coef, best[1]


def node_window_volume(rho, net0, nnet, k0, clad_nm):
    """(B, 1, 3 nnet + 1, ny + 3, n + 3): the permittivity, normalized as (eps - 1) / (eps_ref - 1), whose stride-3
    4x4x4 windows are the closure inputs of the nodes of planes net0 .. net0 + nnet - 1 (silica below the stack and in
    the cladding; the windows never reach the air)."""
    er = eps_ref()
    B_, Z, ny, n = rho.shape
    first = 3 * (net0 - k0) - 2
    last = 3 * (net0 + nnet - 1 - k0) + 2
    below, above = max(-first, 0), max(last - Z, 0)
    assert 20 * above <= clad_nm, "closure windows reach the air above the cladding"
    fs = (EPS_SIO2 - 1) / (er - 1)
    f = fs + rho * (er - EPS_SIO2) / (er - 1)
    f = torch.cat(
        [
            torch.full((B_, below, ny, n), fs, device=rho.device, dtype=rho.dtype),
            f,
            torch.full((B_, above, ny, n), fs, device=rho.device, dtype=rho.dtype),
        ],
        1,
    )[:, first + below : last + below]
    return F.pad(f[:, None], (2, 1, 2, 1, 0, 0), mode="circular")
