"""Density gradient for classical, general (with and without dispersion), L0 and SiN materials."""

import argparse
import warnings
from pathlib import Path

import torch
from splg import Closure
from torchfdtd import DifferentiableSimulation


def example(sin=False, general=None, device=None, l0=None):
    if sin + (general is not None) + (l0 is not None) > 1:
        raise ValueError("Choose one material model")
    learned = sin or general is not None or l0 is not None
    if device is None:
        device = "cuda" if learned and torch.cuda.is_available() else "cpu"
    if sin and device != "cuda":
        raise RuntimeError("The SiN example requires CUDA and CuPy")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Install CUDA PyTorch and CuPy to run on GPU")
    if sin:
        net = Closure.from_pretrained("sin").to(device)
    elif general is not None:
        path = None if general is True else general
        net = Closure.from_pretrained("general", path=path).to(device)
    elif l0 is not None:
        net = Closure.from_pretrained("general-l0", path=None if l0 is True else l0).to(device)
    else:
        net = Closure()
    # Batched z,y,x volume of 20 nm voxels. Each coarse cell spans three voxels per axis.
    z, y, x = torch.meshgrid(
        *(torch.linspace(-1, 1, n, device=device) for n in (18 if sin else 90, 24, 24)), indexing="ij"
    )
    rho = (0.75 * torch.exp(-6 * (x * x + y * y + z * z)))[None].requires_grad_()
    if sin:
        material = net(rho)
    elif general is not None:
        # SiN with its dispersion in air. The poles stay in the slab of cells 10 to 20, away from the absorbers.
        slab = (30, 60)
        inside = torch.zeros(90, 1, 1, device=device)
        inside[slab[0] : slab[1]] = 1
        material = net(*net.mix(rho * inside, 1.0, "SiN"), slab=slab)
        # The engine screens coupled poles by a Ritz estimate. The pole cap of the model bounds the scheme.
        warnings.filterwarnings("ignore", "Coupled Lorentz CFL screened", RuntimeWarning)
    else:
        material = net(1 + (1.7**2 - 1) * rho)
    wavelengths = (0.52, 0.58, 0.65)
    if sin:
        grid = material.grid(256, wavelengths)
    else:
        grid = material.grid(120, wavelengths, source_z=7, monitor_z=23, pml=4)
    t = torch.arange(grid.steps, dtype=rho.dtype, device=device) - 32
    wave = torch.cos(2 * torch.pi * grid.courant * grid.dx * t / 0.58) * torch.exp(-((t / 10) ** 2))
    engine = "cuda" if device == "cuda" else "torch"
    sim = DifferentiableSimulation(grid, operator="hodge", wave=wave, engine=engine, chunk=12)
    field = sim(metric=material.metric, poles=material.poles)
    # Raw coherent exit signal. A transmission efficiency also needs a reference solve.
    power = field[:, :, 0].mean((-2, -1)).abs().square().mean()
    (gradient,) = torch.autograd.grad(power, rho)
    if not torch.isfinite(gradient).all() or not gradient.norm() > 0:
        raise RuntimeError("Invalid density gradient")
    print(
        f"{net.kind} on {device}, grid {grid.shape}, DFT {tuple(field.shape)}, "
        f"mean |Ex0|² {power.item():.6g}, |dL/dρ| {gradient.norm().item():.6g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--sin", action="store_true", help="Use the released SiN checkpoint on GPU")
    model.add_argument(
        "--general",
        nargs="?",
        const=True,
        type=Path,
        metavar="LAST.PT",
        help="Use the published general model (V2) or a checkpoint of the same kind",
    )
    model.add_argument(
        "--general-l0",
        nargs="?",
        const=True,
        type=Path,
        metavar="LAST.PT",
        help="Use the L0 model of arXiv v1 or a checkpoint trained with code/general/train.py",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), help="General uses CUDA when available")
    args = parser.parse_args()
    if args.sin or args.general is not None or args.general_l0 is not None:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    example(args.sin, args.general, args.device, args.general_l0)
