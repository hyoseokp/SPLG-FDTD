"""Density gradient for a CPU dielectric or a published SiN or user-supplied general CUDA model."""

import argparse

import torch
from splg import Closure
from torchfdtd.hodge import HodgeSimulation


def example(sin=False, general=None):
    if sin and general is not None:
        raise ValueError("Choose one material model")
    learned = sin or general is not None
    if learned and not torch.cuda.is_available():
        raise RuntimeError("The learned examples require CUDA and CuPy")
    device = "cuda" if learned else "cpu"
    if sin:
        net = Closure.from_pretrained("sin").to(device)
    elif general is not None:
        net = Closure.from_pretrained("general", path=general).to(device)
    else:
        net = Closure()
    # Batched z,y,x volume of 20 nm voxels. Each coarse cell spans three voxels per axis.
    z, y, x = torch.meshgrid(
        *(torch.linspace(-1, 1, n, device=device) for n in (18 if sin else 90, 24, 24)), indexing="ij"
    )
    rho = (0.75 * torch.exp(-6 * (x * x + y * y + z * z)))[None].requires_grad_()
    material = net(rho) if sin else net(1 + (1.7**2 - 1) * rho)
    wavelengths = (0.52, 0.58, 0.65)
    if sin:
        grid = material.grid(256, wavelengths)
    else:
        grid = material.grid(120, wavelengths, source_z=7, monitor_z=23, pml=4)
    t = torch.arange(grid.steps, dtype=rho.dtype, device=device) - 32
    wave = torch.cos(2 * torch.pi * grid.courant * grid.dx * t / 0.58) * torch.exp(-((t / 10) ** 2))
    sim = HodgeSimulation(grid, wave, engine="cuda" if learned else "torch", chunk=12)
    field = sim.run(metric=material.metric, poles=material.poles)
    # Raw coherent exit signal. A transmission efficiency also needs a reference solve.
    power = field[:, :, 0].mean((-2, -1)).abs().square().mean()
    (gradient,) = torch.autograd.grad(power, rho)
    if not torch.isfinite(gradient).all() or not gradient.norm() > 0:
        raise RuntimeError("Invalid density gradient")
    print(
        f"Grid {grid.shape}, DFT {tuple(field.shape)}, mean |Ex0|² {power.item():.6g}, |dL/dρ| {gradient.norm().item():.6g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--sin", action="store_true", help="Use the released SiN checkpoint on GPU")
    model.add_argument("--general", metavar="LAST.PT", help="Use your general dielectric checkpoint on GPU")
    args = parser.parse_args()
    if args.sin or args.general is not None:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    example(args.sin, args.general)
