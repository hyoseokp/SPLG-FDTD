"""Metric construction without a solver, global layout changes or a training CLI."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torchfdtd.hodge import GENERAL, Fit, HodgeGrid, Lorentz, Metric, classical
from torchfdtd.hodge.metrics import oct_diagonals

from . import dielectric, dispersive, ops
from .general import Closure as GeneralNet
from .poles import Cap, Strengths
from .silicon_nitride import EPS_SIO2, eps_ref, fit_poles
from .sin_model import ClosureSiN, apply_closure


@dataclass(frozen=True)
class Material:
    metric: Metric
    fit: Fit
    dispersion: Lorentz | Strengths | None = None

    @property
    def poles(self):
        """Lorentz poles in the form the engine steps, or None without dispersion."""
        d = self.dispersion
        return d.lorentz() if isinstance(d, Strengths) else d

    @property
    def shape(self):
        t = self.metric.octants
        return (t.shape[-1], t.shape[-2], t.shape[1] - 1)

    def grid(self, steps, wavelengths, *, source_z=None, monitor_z=None, pml=8, pml_profile="symmetric"):
        """Paper grid in µm. Use pml_profile="default" for TorchFDTD's project grading."""
        nx, ny, nz = self.shape
        if isinstance(self.dispersion, Lorentz) and any(not 0.400 <= v <= 0.700 for v in wavelengths):
            raise ValueError("SiN pole fit requires vacuum wavelengths of 400 to 700 nm")
        if isinstance(self.dispersion, Strengths) and any(not 0.410 <= v <= 1.700 for v in wavelengths):
            raise ValueError("The pole fits of the general model cover vacuum wavelengths of 410 to 1700 nm")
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
        """Load a published model or an explicit checkpoint file of the same kind.

        "general": one network for dielectrics with and without Lorentz dispersion (v2).
        "general-l0": the nondispersive network of arXiv v1 (L0). "sin": the SiN network of arXiv v1.
        """
        obj = cls()
        if name == "general":
            if path is None:
                path = _bundled("general_v2_weights", "general/models/V2", "last.pt")
            data = torch.load(path, map_location="cpu", weights_only=True)
            if "fits" not in data:
                raise ValueError("This checkpoint has no pole basis. Load an L0 checkpoint as 'general-l0'.")
            spec, grid = data["stencils"], data["fits"]["grids"]["60"]
            if (tuple(spec["k0"]), tuple(spec["n0"]), spec["dt"]) != (
                GENERAL_V2.k0,
                GENERAL_V2.n0,
                GENERAL_V2.courant,
            ):
                raise ValueError("Custom checkpoint stencils require an explicit calibration envelope")
            obj.net = dispersive.Closure(data["args"]["width"], data["args"]["depth"])
            obj.fit = GENERAL_V2
            obj.w2, obj.m = tuple(grid["w2"]), tuple(spec["m"])
            obj.media = {k: (v["eps_inf"], tuple(v["S"])) for k, v in grid["materials"].items()}
            obj.cap = Cap(obj.m, obj.w2, grid["constants"], data["fits"]["tau"])
            state = data["net"]
        elif name == "general-l0":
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
            raise ValueError("Choose 'general', 'general-l0' or 'sin'")
        obj.net.load_state_dict(state, strict=True)
        obj.kind = name
        return obj.eval().requires_grad_(False)

    def medium(self, material):
        """(eps_inf, pole strengths) of a fitted medium by name, or of a nondispersive refractive index."""
        if isinstance(material, str):
            return self.media[material]
        return float(material) ** 2, (0.0,) * len(self.w2)

    def mix(self, rho, a, b):
        """Voxel fields (eps_inf, strengths) for the fraction rho (B,3*nz,3*ny,3*nx) of medium b in medium a."""
        (ea, sa), (eb, sb) = self.medium(a), self.medium(b)
        e, s = rho.new_tensor([ea, eb]), rho.new_tensor([sa, sb])[..., None, None, None]
        return e[0] + rho * (e[1] - e[0]), s[0] + rho[:, None] * (s[1] - s[0])

    def forward(self, volume, strengths=None, *, slab=None, preparation_dtype=None):
        """(B,3*nz,3*ny,3*nx) relative epsilon, or SiN stack density in [0,1].

        For dielectrics, preparation_dtype=torch.float64 computes the
        classical input in double. The network and output tensors keep
        the volume precision. CPU networks use this option by default.

        With the general model the volume is eps_inf, and strengths
        (B,Q,3*nz,3*ny,3*nx) holds the Lorentz pole strengths of every
        voxel (see mix). slab=(z0, z1) names the voxels of the patterned
        layer between uniform nondispersive layers, as in training.
        """
        if (
            volume.ndim != 4
            or not volume.shape[0]
            or any(n % 3 or n < 6 for n in volume.shape[1:])
            or volume.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("Use a batched FP32/FP64 volume with three fine voxels per coarse cell")
        if self.kind != "general" and (strengths is not None or slab is not None):
            raise ValueError("Pole strengths and slab belong to the general model")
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
        if self.kind == "general":
            return self._general(volume, strengths, slab, preparation_dtype)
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

    def _general(self, eps_inf, s, slab, preparation_dtype):
        w2 = self.w2
        if s is None:
            s = eps_inf.new_zeros(eps_inf.shape[0], len(w2), *eps_inf.shape[1:])
        if s.shape != (eps_inf.shape[0], len(w2), *eps_inf.shape[1:]) or s.dtype != eps_inf.dtype:
            raise ValueError(f"Expected strengths of {len(w2)} poles on the voxels of the volume")
        if s.device != eps_inf.device or not (torch.isfinite(s) & (s >= 0)).all():
            raise ValueError("Expected finite, nonnegative pole strengths on the device of the volume")
        if min(eps_inf.shape[-2:]) < 3 * self.net.depth + 2:
            raise ValueError("Increase the lateral width to fit the general closure padding")

        def chi(lam, dtype):
            return torch.as_tensor(dispersive.chi(lam, w2, self.fit.courant), device=s.device, dtype=dtype)

        with torch.no_grad():
            # Normal dispersion: the index is largest at the short end of the band.
            top = float((eps_inf + torch.einsum("q,bqzyx->bzyx", chi(410.0, s.dtype)[0], s)).max())
            if not (eps_inf.min() >= 1 and top <= self.fit.max_index**2):
                raise ValueError(f"Expected eps_inf >= 1 and an index up to {self.fit.max_index} at 410 nm")
        if preparation_dtype is None:
            # As for L0: double on the CPU, the training precision on CUDA.
            preparation_dtype = eps_inf.dtype if eps_inf.is_cuda else torch.float64
        xr = chi(dispersive.LAM_REF, preparation_dtype)[0]
        t, w = dispersive.classical(eps_inf.to(preparation_dtype), s.to(preparation_dtype), xr, slab)
        vol = dispersive.channels(eps_inf, s, chi(dispersive.IN_LAMS, s.dtype))
        t, scales = self.net(vol, t.to(eps_inf.dtype))
        if not s.any():
            return Material(Metric(top**0.5, t), self.fit)
        w = self.cap.apply(t, [v.to(eps_inf.dtype) * c[:, None] for v, c in zip(w, scales)])
        return Material(Metric(top**0.5, t), self.fit, Strengths(w2, tuple(w), self.m))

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
# Coefficients of code/general/k0n0_60_0.35.json, tested against that file and the checkpoint.
GENERAL_V2 = Fit(
    (
        0.007840372622629918,
        0.08022665888424149,
        0.0044776589308337285,
        0.008866553727863718,
        0.002056872654529748,
        -0.010200298863921889,
    ),
    (
        -0.08071256546237299,
        -0.010910149643198202,
        0.012157745103951834,
        0.012386294010525455,
        0.0003505665634656417,
        -0.014746013017438763,
    ),
    0.35,
    3.5,
    410 / 60,
    3.5,
)
M = (
    0.0006151418319012546,
    -0.032354300420864186,
    -0.00404179856940941,
    -0.005181134331138572,
    0.002020087408200049,
    0.007050361827060806,
)
