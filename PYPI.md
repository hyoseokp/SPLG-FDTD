# SPLG-FDTD

Learned material operators for FDTD on a coarse 60 nm grid. On a Yee grid the discrete curl is exact at any spacing, so SPLG-FDTD keeps the curl and lets a convolutional network correct the electric metric (Hodge operator) through Cholesky factors. In lossless media the discrete Gauss laws, energy conservation, stability at a fixed time step and an exact discrete adjoint hold for every output of the network. The package `splg` builds the corrected material from a 20 nm voxel volume, and [TorchFDTD](https://github.com/hyoseokp/TorchFDTD) does the time stepping and the adjoint. The integration is experimental.

H. Park and Y. Park, "Structure-preserving learned Maxwell solvers for three-dimensional inverse design", [arXiv:2612.15160](https://arxiv.org/abs/2612.15160).

## Install

```sh
python -m pip install splg-fdtd                                      # CPU
python -m pip install "torchfdtd[cuda-kernels]" "splg-fdtd[cuda]"    # CUDA 12, after a CUDA build of PyTorch
```

The distribution is `splg-fdtd` and the import is `splg`. It needs Python 3.10 or later, PyTorch 2.4 or later and TorchFDTD 1.8 or 1.9. The three trained networks ship in the wheel.

## Check the scope first

```sh
python -m splg.applicability --media 3.48 SiO2 --wavelengths 850 1550
```

This prints JSON with every failed rule and exits with 2 when the problem is out of scope. The general network covers lossless media of index 1 to 3.5, and SiO2, SiN, Al2O3, HfO2 and TiO2 with their dispersion, for vacuum wavelengths from 410 to 1700 nm (TiO2 from 420 nm) with at least 3.5 coarse cells per wavelength in the medium. Metals and absorbing media are outside it; use TorchFDTD on a fine grid for those.

## Density gradient on CPU

```python
import torch
from splg import Closure
from torchfdtd import DifferentiableSimulation

net = Closure.from_pretrained("general")  # general network V2; "general-l0", "sin" or Closure() for classical
# Batched z, y, x relative permittivity on 20 nm voxels, three per 60 nm cell and axis.
z, y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in (90, 24, 24)), indexing="ij")
rho = (0.75 * torch.exp(-6 * (x * x + y * y + z * z)))[None].requires_grad_()
material = net(1 + (1.7**2 - 1) * rho)
grid = material.grid(120, (0.52, 0.58, 0.65), source_z=7, monitor_z=23, pml=4)
t = torch.arange(grid.steps, dtype=rho.dtype) - 32
wave = torch.cos(2 * torch.pi * grid.courant * grid.dx * t / 0.58) * torch.exp(-((t / 10) ** 2))
sim = DifferentiableSimulation(grid, operator="hodge", wave=wave, engine="torch", chunk=12)
field = sim(metric=material.metric, poles=material.poles)  # DFT fields at the monitor
power = field[:, :, 0].mean((-2, -1)).abs().square().mean()
(gradient,) = torch.autograd.grad(power, rho)  # one value per voxel
```

`"general"` (V2) handles dielectrics with and without Lorentz dispersion on CPU or CUDA, `"general-l0"` is the L0 network of arXiv v1, and `"sin"` is the SiN network of arXiv v1, which needs CUDA and CuPy. [`examples/metric.py`](https://github.com/hyoseokp/SPLG-FDTD/blob/main/examples/metric.py) also runs the dispersive and SiN cases.

The error depends on the structure. Compare a new problem with a finer grid before quoting numbers.

## Documentation

- [Repository and paper results](https://github.com/hyoseokp/SPLG-FDTD)
- [Migration guide](https://github.com/hyoseokp/SPLG-FDTD/blob/main/docs/MIGRATION.md) and [validation](https://github.com/hyoseokp/SPLG-FDTD/blob/main/docs/VALIDATION.md)
- [Guide for AI agents](https://github.com/hyoseokp/SPLG-FDTD/blob/main/AGENTS.md)
- The code and data of the paper: tag [v1.0.0](https://github.com/hyoseokp/SPLG-FDTD/tree/v1.0.0) and [Zenodo](https://doi.org/10.5281/zenodo.25126994)

If you use SPLG-FDTD in research, please cite [arXiv:2612.15160](https://doi.org/10.48550/arXiv.2612.15160). License: MIT.
