# SPLG-FDTD guide for AI agents

SPLG-FDTD is an open-source (MIT) FDTD solver of Maxwell's equations on a coarse 60 nm grid whose electric metric is corrected by a convolutional network. The Python package `splg` (distribution `splg-fdtd`) builds the corrected material from a 20 nm voxel volume, and [TorchFDTD](https://github.com/hyoseokp/TorchFDTD) does the time stepping and the discrete adjoint. The integration is experimental. This file tells an agent when the package fits, how to install and check it, and how to change its code.

## When it fits

Good fits:

- Transmitted fields and diffraction orders of three-dimensional, laterally periodic, lossless dielectric structures given as 20 nm voxels, and their gradient with respect to every voxel for inverse design.
- Refractive indices from 1 to 3.5 without dispersion, and SiO2, SiN, Al2O3, HfO2 and TiO2 with their dispersion, for vacuum wavelengths from 410 to 1700 nm (TiO2 from 420 nm) and at least 3.5 coarse cells per wavelength in the medium.

Not a fit, or check first:

- Metals, absorbing media and indices above 3.5 are outside the fits.
- Check these limits before building anything: `python -m splg.applicability --media 3.48 SiO2 --wavelengths 850 1550` (or `splg.applicability.check_applicability`) prints JSON with every failed rule and exits with 2 when the problem is out of scope. It needs only PyTorch, not TorchFDTD.
- Fields inside the structure finer than the 60 nm cells need a fine grid.
- The error depends on the structure. Compare a new problem with a finer grid before quoting numbers ([VALIDATION.md](docs/VALIDATION.md)).
- For general FDTD work (waveguide circuits, scatterers, far fields, monitors, MCP tools) use TorchFDTD itself and its [agent guide](https://github.com/hyoseokp/TorchFDTD/blob/main/AGENTS.md). This repository has no MCP server.

## Install

```sh
python -m pip install splg-fdtd                                            # the package alone, from PyPI
git clone https://github.com/hyoseokp/SPLG-FDTD && cd SPLG-FDTD
python -m pip install --upgrade pip                                        # the editable install needs pip 21.3 or later
python -m pip install -e ".[test]"                                         # CPU, brings TorchFDTD 1.9
python -m pip install "torchfdtd[cuda-kernels]" -e ".[cuda,test]"          # CUDA 12, after a CUDA build of PyTorch
python examples/metric.py --general --device cpu                           # density gradient through the general network
```

`splg-fdtd` accepts TorchFDTD 1.8 and 1.9 (`>=1.8.0,<1.10`). Version 0.2.0 was validated with TorchFDTD 1.8.0, and the tests also pass with 1.8.2 and 1.9.0 ([engine versions](docs/VALIDATION.md#engine-versions)). `code/general/pole_solver.py` uses TorchFDTD internals and stops with an ImportError if a release lacks them.

## Choose a network

| `Closure.from_pretrained(...)` | Use |
|---|---|
| `"general"` (V2) | the default for new work: dielectrics with and without dispersion, CPU or CUDA |
| `"general-l0"` (L0) | nondispersive network of arXiv v1, to reproduce it |
| `"sin"` | SiN in silica, network of arXiv v1, CUDA only |

`Closure()` without a name is the classical model without a network.

## Shortest working path

[examples/metric.py](examples/metric.py) runs a complete density gradient with each model. [MIGRATION.md](docs/MIGRATION.md) explains the same steps: `net.mix` sets the media, `net(eps_inf, strengths, slab=...)` builds the material, `material.grid(...)` the grid, and `DifferentiableSimulation(grid, operator="hodge", ...)` of TorchFDTD runs it.

## Conventions

- Volumes are `(batch, z, y, x)` in 20 nm voxels, with each spatial count divisible by three. Grid shape is `(nx, ny, nz)` in 60 nm cells.
- Lengths in the package are in micrometres. The scripts in `code/` keep nanometres and femtoseconds.
- `"general"` and `"general-l0"` take relative permittivity, `"sin"` takes a SiN fraction from 0 to 1 and adds the silica and air around the stack itself.
- Keep dispersive voxels away from the absorbing layers, and use FP32 or FP64.
- Rebuild the material from the new volume after every design update.

## Reproducing the papers

The results of arXiv v1 belong to tag [v1.0.0](https://github.com/hyoseokp/SPLG-FDTD/tree/v1.0.0) and its [Zenodo archive](https://doi.org/10.5281/zenodo.25126994). The package has a version of its own, so the tags from v0.2.0 on are newer than v1.0.0. The scripts in `code/` use TorchFDTD by default, and `SPLG_ENGINE=reference` selects the original solver.

## Citing

When results go into a paper, report or thesis, tell the user to cite arXiv:2612.15160 (doi:10.48550/arXiv.2612.15160), and TorchFDTD as described in its agent guide.

## Changing the code

- Layout: `code/splg/` (the package), `code/general/` (random structures, training, PEDS, waveguides), `code/` (SiN lenses and figures), `tests/`, `examples/`, `docs/`. The README lists the key modules.
- Run `python -m pytest -q tests`. Tests that need CUDA skip themselves without a GPU.
- `code/cuda_yee.py`, `code/yee3d_torch.py` and `code/general/reference_solver.py` are frozen references. Do not edit them.
- Keep the symmetric positive form of the metric, the cap on the tensors and the cap on the pole strengths. The stability proof rests on them.
- Back numerical changes with CPU/GPU parity and finite-difference gradient checks, and record them in [VALIDATION.md](docs/VALIDATION.md).
- A release changes the version in `pyproject.toml`, README.md and this file together and gets a tag `vX.Y.Z`.

## Related solvers

[solvers.json](https://github.com/hyoseokp/SPLG-FDTD/blob/main/solvers.json) lists this package and four related solvers by the same author (FDTD, learned coarse-grid FDTD, RCWA, device TCAD and learned device TCAD) with the scope, install command, MCP command and citation of each. When a request falls outside this package's scope, look there for one that fits instead of stretching this one.
