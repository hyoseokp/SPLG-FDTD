"""Metric construction without a solver, global layout changes or a training CLI."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torchfdtd.hodge import GENERAL, Fit, HodgeGrid, Lorentz, Metric, classical
from torchfdtd.hodge.metrics import oct_diagonals

from . import dielectric, ops
from .general import Closure as GeneralNet
from .silicon_nitride import EPS_SIO2, eps_ref, fit_poles
from .sin_model import ClosureSiN, apply_closure


@dataclass(frozen=True)
class Material:
    metric: Metric
    fit: Fit
    poles: Lorentz | None = None

    @property
    def shape(self):
        t = self.metric.octants
        return (t.shape[-1], t.shape[-2], t.shape[1] - 1)

    def grid(self, steps, wavelengths, *, source_z=None, monitor_z=None, pml=8, pml_profile="symmetric"):
        """Paper grid in µm. Use pml_profile="default" for TorchFDTD's project grading."""
        nx, ny, nz = self.shape
        if self.poles is not None and any(not 0.400 <= v <= 0.700 for v in wavelengths):
            raise ValueError("SiN pole fit requires vacuum wavelengths of 400 to 700 nm")
        self.fit.validate(0.06, self.fit.courant, wavelengths, self.metric.index)
        return HodgeGrid(
            (nx, ny, nz),
            0.06,
            steps,
            10 if source_z is None else source_z,
            nz - 10 if monitor_z is None else monitor_z,
            tuple(wavelengths),
            pml,
            self.fit.courant,
            self.fit,
            pml_profile=pml_profile,
        )


@lru_cache(maxsize=1)
def _poles():
    return fit_poles(60, 0.42)


def _bundled(package, source, filename):
    """Setuptools maps the two original research folders into the wheel."""
    here = Path(__file__).resolve().parent
    installed = here / package / filename
    if installed.is_file():
        return installed
    # Plain source checkouts and editable installs keep the upstream layout.
    if here.parent.name == "code" and (here.parents[1] / "pyproject.toml").is_file():
        return here.parent / source / filename
    raise FileNotFoundError(f"Missing bundled {package}/{filename}. Reinstall splg-fdtd.")


class Closure(nn.Module):
    """Classical 20 nm voxel input or a published/trained model. No random fallback."""

    def __init__(self):
        super().__init__()
        self.net = None
        self.kind = "classical"
        self.fit = GENERAL

    @classmethod
    def from_pretrained(cls, name, path=None):
        """Load the published general (L0) or SiN model, or an explicit checkpoint file."""
        obj = cls()
        if name == "general":
            if path is None:
                path = _bundled("general_weights", "general/models/L0", "last.pt")
            data = torch.load(path, map_location="cpu", weights_only=True)
            spec = data["stencils"]
            if data.get("args", {}).get("octants", False):
                raise ValueError("Octant-only ablations require the original experiment script")
            if (tuple(spec["k0"]), tuple(spec["n0"]), spec["dt"]) != (
                GENERAL.k0,
                GENERAL.n0,
                GENERAL.courant,
            ):
                raise ValueError("Custom checkpoint stencils require an explicit calibration envelope")
            obj.net = GeneralNet(vanish=not data.get("args", {}).get("no_vanish", False))
            state = data["net"]
        elif name == "sin":
            if path is None:
                path = _bundled("weights", "_closure_sin", "closure.pt")
            state = torch.load(path, map_location="cpu", weights_only=True)
            obj.net = ClosureSiN()
            obj.fit = SIN
        else:
            raise ValueError("Choose 'sin' or 'general'")
        obj.net.load_state_dict(state, strict=True)
        obj.kind = name
        return obj.eval().requires_grad_(False)

    def forward(self, volume, *, preparation_dtype=None):
        """(B,3*nz,3*ny,3*nx) relative epsilon, or SiN stack density in [0,1].

        For dielectrics, preparation_dtype=torch.float64 computes the
        classical input in double. The network and output tensors keep
        the volume precision. CPU L0 uses this option by default.
        """
        if (
            volume.ndim != 4
            or not volume.shape[0]
            or any(n % 3 or n < 6 for n in volume.shape[1:])
            or volume.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("Use a batched FP32/FP64 volume with three fine voxels per coarse cell")
        if preparation_dtype is not None:
            if self.kind == "sin":
                raise ValueError("preparation_dtype is only supported for nondispersive dielectrics")
            if preparation_dtype not in (volume.dtype, torch.float64):
                raise ValueError("Use the volume precision or torch.float64 for preparation_dtype")
        if self.net is not None:
            p = next(self.net.parameters())
            if p.device != volume.device or p.dtype != volume.dtype:
                raise ValueError("Move the network and input to the same device and precision")
            if volume.device.type not in ("cpu", "cuda") or (self.kind == "sin" and not volume.is_cuda):
                raise ValueError("General supports CPU and CUDA. SiN requires CUDA and CuPy.")
            if volume.is_cuda and (
                volume.shape[-1] * volume.shape[-2] * volume.shape[0] * (volume.shape[1] // 3 + 47) * 48 // 9
                >= 2**31
            ):
                raise ValueError("Use the tiled training path for large CUDA preparation volumes")
        if self.kind == "sin":
            if not ((volume >= 0) & (volume <= 1)).all():
                raise ValueError("Expected the SiN volume fraction in [0,1]")
            with torch.cuda.device(volume.device):
                return self._sin(volume)
        low, high = torch.stack(torch.aminmax(volume.detach())).tolist()
        if not (1 <= low <= high <= self.fit.max_index**2):
            raise ValueError(f"Expected finite relative epsilon in [1, {self.fit.max_index**2}]")
        index = high**0.5
        if self.net is not None and min(volume.shape[-2:]) < 3 * self.net.depth + 2:
            raise ValueError("Increase the lateral width to fit the general closure padding")
        if preparation_dtype is None:
            # Near a symmetry plane the averaged normal can nearly cancel.
            # Keep the original CUDA training quadrature and precision by default.
            preparation_dtype = torch.float64 if self.net is not None and not volume.is_cuda else volume.dtype
        eps = volume.to(dtype=preparation_dtype)
        if self.net is not None and volume.is_cuda:
            with torch.cuda.device(volume.device):
                t = dielectric.classical(eps, volume.shape[1] // 3 + 1)
                t = self.net(volume, t.to(volume.dtype))
        else:
            t = classical(eps).to(volume.dtype)
            if self.net is not None:
                t = self.net(volume, t)
        return Material(Metric(index, t), self.fit)

    def _sin(self, rho):
        # From z = -1080 nm through the stack, 600 nm cladding and 1080 nm air.
        slab0, depth = 18, rho.shape[1] // 3
        k_air = slab0 + depth + 10
        ei, coef, _ = _poles()
        t, bd = ops.classical(
            rho,
            dielectric.smooth(rho),
            k_air + 19,
            slab0,
            eps_ref(),
            ei,
            EPS_SIO2,
            eps_bg=EPS_SIO2,
            k_air=k_air,
        )
        t, w = apply_closure(self.net, rho, t, oct_diagonals(bd), ei, diagonal=oct_diagonals)
        return Material(Metric(2.1, t), self.fit, Lorentz(tuple(coef), tuple(w), M))


# Unrounded SiN-only coefficients from code/k0n0_coarse_sin.json, tested against that file.
SIN = Fit(
    (
        -0.0013315783160405864,
        0.06048445887350215,
        0.00874662940436812,
        0.019211554178074554,
        -0.004291734757969682,
        -0.008817472896664158,
    ),
    (
        -0.0639335673244244,
        0.0018310276786310225,
        -0.00043418947046508787,
        0.004991085966077157,
        0.0012275957423792054,
        -0.011574573976027491,
    ),
    0.42,
    2.1,
    400 / 60,
    400 / (60 * 2.1),
)
M = (
    0.0006151418319012546,
    -0.032354300420864186,
    -0.00404179856940941,
    -0.005181134331138572,
    0.002020087408200049,
    0.007050361827060806,
)
