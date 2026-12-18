"""Check a problem against the documented scope of the general (V2) network before running it.

Only TorchFDTD-free imports here, so an agent can call it before the engine is installed:

    python -m splg.applicability --media 3.48 SiO2 --wavelengths 420 700
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

DX_NM = 60.0  # coarse cell of the networks
MIN_CELLS = 3.5  # coarse cells per wavelength in the medium
INDEX_RANGE = (1.0, 3.5)
WAVELENGTH_RANGE_NM = (410.0, 1700.0)
MIN_WAVELENGTH_NM = {"TiO2": 420.0}


@lru_cache(maxsize=1)
def _fits():
    """(dt, w2, {name: (eps_inf, S)}) of the dispersive media in the bundled V2 checkpoint, in 60 nm grid units."""
    import torch

    here = Path(__file__).resolve().parent
    path = here / "general_v2_weights" / "last.pt"
    if not path.is_file():  # source checkout or editable install
        path = here.parent / "general" / "models" / "V2" / "last.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    grid = data["fits"]["grids"]["60"]
    media = {k: (v["eps_inf"], tuple(v["S"])) for k, v in grid["materials"].items()}
    return float(data["stencils"]["dt"]), tuple(grid["w2"]), media


def refractive_index(medium, wavelength_nm):
    """Real refractive index of a fitted medium by name, or of a constant index (a number).

    A named medium gets the response of the leapfrog poles the grid steps, as in splg.dispersive.chi.
    """
    if not isinstance(medium, str):
        return float(medium.real if isinstance(medium, complex) else medium)
    dt, w2, media = _fits()
    eps_inf, s = media[medium]
    w = 2 * math.pi * DX_NM / wavelength_nm
    wd2 = (2 / dt * math.sin(w * dt / 2)) ** 2
    return (eps_inf + sum(sq / (wq - wd2) for sq, wq in zip(s, w2))) ** 0.5


def check_applicability(media, wavelengths_nm):
    """Whether the general network covers these media at these vacuum wavelengths.

    media: refractive indices (numbers; complex means absorbing) or fitted names such as "SiO2" or "TiO2".
    Returns a JSON-ready dict. "applicable" False lists every failed rule in "issues" with a code.
    """
    media, wavelengths = list(media), sorted(float(v) for v in wavelengths_nm)
    if not media or not wavelengths:
        raise ValueError("Give at least one medium and one wavelength")
    issues = []

    def issue(code, message, **extra):
        issues.append({"code": code, "message": message, **extra})

    names = set(_fits()[2]) if any(isinstance(m, str) for m in media) else set()
    known = []
    for m in media:
        if isinstance(m, str) and m not in names:
            issue("UNKNOWN_MEDIUM", f"{m!r} is not a fitted medium; fitted: {sorted(names)}")
        elif isinstance(m, complex) and m.imag != 0:
            issue("ABSORBING_MEDIUM", f"Index {m} absorbs; metals and absorbing media are outside the fits")
        else:
            known.append(m.real if isinstance(m, complex) else m)

    low, high = WAVELENGTH_RANGE_NM
    for m in known:
        floor = MIN_WAVELENGTH_NM.get(m, low) if isinstance(m, str) else low
        if wavelengths[0] < floor or wavelengths[-1] > high:
            issue("WAVELENGTH_OUT_OF_RANGE", f"{m}: the fits cover {floor:g} to {high:g} nm", medium=m)
        if not isinstance(m, str) and not INDEX_RANGE[0] <= float(m) <= INDEX_RANGE[1]:
            issue("INDEX_OUT_OF_RANGE", f"Index {m} is outside {INDEX_RANGE[0]:g} to {INDEX_RANGE[1]:g}", medium=m)
    known = [m for m in known if isinstance(m, str) or float(m) > 0]  # no wavelength in a medium of index <= 0

    cells = None
    if known:
        # Normal dispersion: the shortest wavelength has the fewest cells; check all of them to be safe.
        cells = min(lam / (refractive_index(m, lam) * DX_NM) for m in known for lam in wavelengths)
        if cells < MIN_CELLS:
            n_max = max(refractive_index(m, wavelengths[0]) for m in known)
            issue(
                "INSUFFICIENT_SPATIAL_RESOLUTION",
                f"{cells:.2f} coarse cells per wavelength in the medium, at least {MIN_CELLS} needed",
                minimum_supported_wavelength_nm=round(MIN_CELLS * n_max * DX_NM, 1),
            )

    return {
        "applicable": not issues,
        "issues": issues,
        "cells_per_wavelength_min": None if cells is None else round(cells, 3),
        "cells_per_wavelength_required": MIN_CELLS,
        "coarse_cell_nm": DX_NM,
        "recommended_solver": "splg-fdtd" if not issues else "torchfdtd",
        "note": "Inside the scope the error still depends on the structure; compare with a finer grid before quoting "
        "numbers (docs/VALIDATION.md).",
    }


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m splg.applicability", description=check_applicability.__doc__)
    p.add_argument("--media", nargs="+", required=True, help="indices (3.48, 2+0.1j) or fitted names (SiO2, TiO2)")
    p.add_argument("--wavelengths", nargs="+", type=float, required=True, help="vacuum wavelengths in nm")
    a = p.parse_args(argv)

    def parse(text):
        try:
            return complex(text.replace("i", "j")) if "j" in text or "i" in text else float(text)
        except ValueError:
            return text

    result = check_applicability([parse(m) for m in a.media], a.wavelengths)
    print(json.dumps(result, indent=2))
    return 0 if result["applicable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
