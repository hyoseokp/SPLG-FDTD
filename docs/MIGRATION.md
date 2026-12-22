# Using SPLG materials with TorchFDTD

This branch separates the learned material from the Maxwell calculation.
The Python integration is experimental. Compare a new problem against a
finer mesh, check reversal error on the design support, and keep the exact
model weights and stencil calibration with the experiment.

## Changes in 0.3.1

* The requirement is `torchfdtd>=1.8.0,<1.10`. The tests pass with TorchFDTD
  1.9.0 ([engine versions](VALIDATION.md#engine-versions)). 0.3.1 is the
  first version on PyPI.

## Changes in 0.3.0

* `splg-fdtd` is on PyPI: `python -m pip install splg-fdtd`.
* `splg.applicability.check_applicability` and `python -m splg.applicability`
  check media and wavelengths against the scope of the general network V2
  before a run.
* The requirement is `torchfdtd>=1.8.0,<1.9`. The tests pass with TorchFDTD
  1.8.0 and 1.8.2 ([engine versions](VALIDATION.md#engine-versions)).

## Changes in 0.2.0

* `Closure.from_pretrained("general")` now loads the general network V2,
  one network for dielectrics with and without dispersion, at Courant
  number 0.35. Before 0.2.0 this name loaded L0.
* The networks of the paper keep explicit names. `"general-l0"` loads L0
  (Courant number 0.42) and `"sin"` loads the SiN network, with unchanged
  weights and results. A checkpoint from `code/general/train.py` loads as
  `Closure.from_pretrained("general-l0", path=...)`.
* `splg-fdtd` requires `torchfdtd>=1.8.0,<1.9`. Release 1.8.0 has
  `DifferentiableSimulation(grid, operator="hodge", wave=...)` in place of
  `torchfdtd.hodge.HodgeSimulation`, and the result of a run is
  `sim(metric=..., poles=...)` in place of `sim.run(...)`.
* `Material.poles` is computed from `Material.dispersion`. For V2 the
  latter holds one strength per pole and edge.

## Install the pair

Start in a clean environment with a compatible PyTorch build. The package
accepts TorchFDTD 1.8 and 1.9 and was tested with 1.8.0, the first release with
the Hodge module, 1.8.2 and 1.9.0. It contains
the common simulation entry point ([PR #12](https://github.com/hyoseokp/TorchFDTD/pull/12))
and the transpose of the electric metric with filtered poles that the
per-pole solver uses ([PR #13](https://github.com/hyoseokp/TorchFDTD/pull/13)).
The 1.5.0 and 1.6.0 releases predate this module.

The package alone installs from PyPI with `python -m pip install splg-fdtd`.
The examples and tests need the source tree:

```bash
git clone https://github.com/hyoseokp/SPLG-FDTD
cd SPLG-FDTD
python -m pip install -e ".[test]"
python examples/metric.py
python examples/metric.py --general --device cpu
```

Classical and general dielectric calculations support CPU PyTorch.
The SiN closure and the paper scripts require CUDA PyTorch and CuPy.
For a CUDA 12 setup, use

```bash
python -m pip install "torchfdtd[cuda-kernels]" -e ".[cuda,test]"
python examples/metric.py --general --device cuda
python examples/metric.py --sin
python -m pytest -q -s tests
```

The distributions are `torchfdtd` and `splg-fdtd`. The Python imports are
`torchfdtd` and `splg`. Matplotlib is needed for figure scripts. Use FP32
or FP64 for propagation. FP16, BF16 and automatic mixed precision are
outside the tested path.

## General calculation with dispersion (V2)

The source tree and wheel include the [general network V2](../code/general/models/V2),
trained for 6,000 iterations on 2,000 random structures of two materials.
Its checkpoint holds the pole fits of SiO₂, SiN, Al₂O₃, HfO₂ and TiO₂ on
the 60 nm grid. A medium is a name from this list or a refractive index
without dispersion. This example differentiates a raw exit signal with
respect to the fraction of SiN in every fine voxel of a slab in air.

```python
import torch
from splg import Closure
from torchfdtd import DifferentiableSimulation

net = Closure.from_pretrained("general")
slab = (30, 60)  # voxels of the patterned layer along z
z = torch.linspace(-1, 1, 90)
rho = torch.zeros(1, 90, 24, 24)
rho[:, slab[0] : slab[1]] = torch.exp(-12 * z[slab[0] : slab[1]].square())[None, :, None, None]
rho.requires_grad_()
eps_inf, strengths = net.mix(rho, 1.0, "SiN")  # fraction rho of SiN in a medium of index 1
material = net(eps_inf, strengths, slab=slab)
grid = material.grid(120, (0.52, 0.58, 0.65), source_z=7, monitor_z=23, pml=4)
t = torch.arange(grid.steps, dtype=rho.dtype) - 32
pulse = torch.cos(2 * torch.pi * grid.courant * grid.dx * t / 0.58) * torch.exp(-(t / 10)**2)
sim = DifferentiableSimulation(grid, operator="hodge", wave=pulse, chunk=12)
field = sim(metric=material.metric, poles=material.poles)
power = field[:, :, 0].mean((-2, -1)).abs().square().mean()
(gradient,) = torch.autograd.grad(power, rho)
```

`net(eps_inf)` alone is a volume without dispersion. The volume covers the
whole domain. `slab=(z0, z1)` names the voxels of the patterned layer, in
multiples of three. The interface normals then come from this layer alone,
as in training, and the voxels outside must form laterally uniform layers
without dispersion. Without `slab` the normals come from the whole volume.
Keep the poles away from the absorbing layers.

`material.metric` holds the octant tensors of the permittivity at infinite
frequency. `material.dispersion.values` holds the strength of each of the
four poles on every x, y and z edge, after the pole cap. The engine steps
poles of one weight per edge, shared by the poles. `material.poles` returns
that form. It exists when the dispersive voxels hold one dispersive medium,
as above, and raises an error for two dispersive media in one volume. For
those, `code/general/pole_solver.py` steps one strength per pole and edge
on periodic cells with a source profile, forward and transposed:

```python
from pole_solver import PoleSolver  # code/general, CUDA

solver = PoleSolver(net.w2, net.m)
field = solver.run(material.metric.octants, profile, material.dispersion.values)
```

It uses internals of TorchFDTD 1.8 and 1.9 (tested with 1.8.0, 1.8.2 and 1.9.0) and stops with an ImportError if a release lacks them. [`validate_v2.py`](../code/general/validate_v2.py)
shows the complete call. The engine has no stability proof for coupled
poles, screens them with a Ritz estimate and warns that it did. For V2
the pole cap bounds the complete scheme (see [the validation guide](VALIDATION.md#pole-cap)).
The engine also refuses an estimate above 0.98, and the cap allows 0.99.
In the tests the estimate of V2 was 0.64.

The pole fits cover 410 to 1700 nm, and `material.grid` rejects other
wavelengths for a volume with dispersion. The index of the band is
largest at its short end, so the wavelength rule λ₀/h ≥ 3.5 n uses the
index at 410 nm. On CUDA the network runs in the precision of the input
with the convolution settings of the process. PyTorch enables TF32
convolutions by default. They change the orders of the held-out
structures by up to 1e−3 of the largest order.

## General dielectric calculation with L0

The source tree and wheel also include the [L0 model](../code/general/models/L0)
of the paper, trained for 4,000 iterations on 168 random structures
without dispersion. The [60-device comparison](VALIDATION.md#published-general-dielectric-model)
and [inverse-design benchmark](VALIDATION.md#general-dielectric-with-l0)
use these weights. This example differentiates a raw exit signal
with respect to every fine permittivity voxel.

```python
import torch
from splg import Closure
from torchfdtd import DifferentiableSimulation

net = Closure.from_pretrained("general-l0")
z = torch.linspace(-1, 1, 90)
eps = (1 + 1.8 * torch.exp(-12 * z.square()))[None, :, None, None]
eps = eps.expand(1, 90, 24, 24).clone().requires_grad_()
material = net(eps)
grid = material.grid(120, (0.52, 0.58, 0.65), source_z=7, monitor_z=23, pml=4)
t = torch.arange(grid.steps, dtype=eps.dtype) - 32
pulse = torch.cos(2 * torch.pi * grid.courant * grid.dx * t / 0.58) * torch.exp(-(t / 10)**2)
sim = DifferentiableSimulation(grid, operator="hodge", wave=pulse, chunk=12)
field = sim(metric=material.metric)
power = field[:, :, 0].mean((-2, -1)).abs().square().mean()
(gradient,) = torch.autograd.grad(power, eps)
```

For CUDA, move the network, input and waveform to the same device and
choose `engine="cuda"`. CUDA L0 uses the training kernels, including
the original grouped edge quadrature. CPU L0 uses TorchFDTD's PyTorch
quadrature and the same Cholesky correction as `train3d.py`. To reduce
cancellation at symmetric edges, CPU L0 computes the classical input in
FP64, then casts it to the network precision. This costs additional
temporary CPU memory. The conversion preserves autograd. Compare CPU
and CUDA in FP64 for nearly vanishing interface normals. [The runnable example](../examples/metric.py)
also supports an explicit file from `code/general/train.py`. A
[one-sample training check](VALIDATION.md#research-script-checks)
exercises that override.

```bash
python examples/metric.py --general-l0 /path/to/run/last.pt
```

### Reducing cancellation on symmetric interfaces

On nearly symmetric lattices, normalizing a small spatially averaged
gradient can amplify FP32 roundoff. To keep the CNN, propagation and
returned tensors in FP32 while forming the classical input in FP64, use
the following call in place of `material = net(eps)`.

```python
material = net(eps, preparation_dtype=torch.float64)
```

This is opt-in on CUDA, where L0 and V2 normally use the input precision
to reproduce training. It is the default for both on CPU. The casts preserve
gradients. The extra precision needs more temporary memory. It reduced
the largest relative order difference against full FP64 on the 60-device
test from 8.72e−4 to 4.37e−6. See the
[precision study](VALIDATION.md#coarse-precision-on-all-60-structures).
`Closure()` also accepts this option for a classical dielectric. A
lower precision than the provided volume and overrides on the SiN
checkpoint raise errors.

## A differentiable SiN calculation

```python
import torch
from splg import Closure
from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import CUDAOptions

# Use full FP32 convolutions for gradient comparisons.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
net = Closure.from_pretrained("sin").cuda()
rho = torch.full((1, 18, 24, 24), 0.4, device="cuda", requires_grad=True)
material = net(rho)
grid = material.grid(256, (0.52, 0.58, 0.65))
t = torch.arange(grid.steps, device=rho.device, dtype=rho.dtype) - 32
wave = torch.cos(2 * torch.pi * grid.courant * grid.dx * t / 0.58) * torch.exp(-(t / 10)**2)
sim = DifferentiableSimulation(grid, operator="hodge", wave=wave, engine="cuda", chunk=12)
field = sim(metric=material.metric, poles=material.poles)
power = field[:, :, 0].mean((-2, -1)).abs().square().mean()
gradient, = torch.autograd.grad(power, rho)
```

The observable here is the coherent exit-plane signal. For transmission
or efficiency use an incident-only calculation and the correct impedance,
aperture and order normalization. Every design update should rebuild
`material` from the new volume. The public simulation checks its band,
metric and pole stability again. A warning about the coupled Lanczos
estimate means that a sufficient analytic bound was inconclusive.

For this **specific 360 nm stack** and padding, replace the run above by

```python
options = CUDAOptions(reverse=(11, 41), trace="device", graph=True, active=(14, 28))
field = sim(metric=material.metric, poles=material.poles, cuda=options)
```

This reconstructs an interior, recording three planes per face. Optimize
only octants on nodes 12 through 41 in this example. W must vanish outside
12 through 40. Include every plane affected by smoothing and by the
network. The lower active node must have zero off-diagonal coupling if it
has a half-edge below the active interval. Leave a two-plane margin around
nonzero W for the coupling stencil. Use the default checkpoint path for
full-domain gradients. Recompute a fresh forward for each backward.
The example disables TF32 for the network. These are process settings.
The library leaves them to the caller. For a small gradient, compare
with a checkpointed run and repeat in FP64 before choosing a storage mode.
Use `trace="cpu"` or multiple segments without graph replay to reduce
device record storage. Inspect [the engine notes](https://github.com/hyoseokp/TorchFDTD/blob/v1.8.0/docs/HODGE.md)
for units, memory formulas, CFL checks and unsupported combinations.

## Input conventions

| Entry point | Input and weights | Geometry |
| --- | --- | --- |
| `Closure()` | Relative permittivity, no learned parameters | Entire 20 nm voxel volume, including padding. Three voxels along each axis form a 60 nm cell. |
| `Closure.from_pretrained("general")` | Bundled `code/general/models/V2/last.pt`. Inputs are the permittivity at infinite frequency and, with dispersion, the strengths of four poles per voxel (`net.mix`). | Same as classical with at least 15 fine voxels per lateral axis for the CNN padding. `slab=(z0, z1)` for a patterned layer between uniform layers. |
| `Closure.from_pretrained("general", path="run/last.pt")` | Override V2 with a checkpoint of the same kind, containing `net`, `args`, `stencils` and `fits`. | Same as V2, with the general 0.35 pair. |
| `Closure.from_pretrained("general-l0")` | Bundled `code/general/models/L0/last.pt`. Input is relative permittivity. | Same as classical with at least 15 fine voxels per lateral axis for the CNN padding. |
| `Closure.from_pretrained("general-l0", path="run/last.pt")` | Override L0 with a checkpoint from `code/general/train.py` containing `net`, `args` and `stencils`. | Same as L0. Use the supplied general 0.42 pair and a standard network. |
| `Closure.from_pretrained("sin")` | The bundled `code/_closure_sin/closure.pt`. Input is a SiN fraction from zero to one in silica. | Supply the stack alone. The wrapper adds 18 coarse planes of silica below, 10 of silica above and 18 of air. |

Volumes use (batch,z,y,x), with each spatial count divisible by three.
Grid shape is (nx,ny,nz). All public lengths are in µm. The classical and
general models include the **whole** periodic-xy device box. Use
`material.grid(steps, wavelengths, source_z=..., monitor_z=..., pml=...)`
to choose the two interior node indices. SPLG's `material.grid` and
study scripts select `pml_profile="symmetric"` to reproduce the paper.
Pass `pml_profile="default"` to `material.grid` to use the grading of
a default TorchFDTD project face. A direct `HodgeGrid` uses the latter
unless you specify a profile. Both use the shared CPML implementation.

The SiN model uses its own
dispersion fit and two lossless Lorentz poles for 400–700 nm. General
dielectrics use the dimensionless band λ₀/h ≥ max(410/60,3.5 n) and
1 ≤ n ≤ 3.5, for L0 at Courant number 0.42 and for V2 at 0.35. The DFT is complex (batch,frequency,2,ny,nx) on Ex and Ey
edges, with a positive exponential and time integration in fs.

An explicit path takes precedence. A missing file, incompatible parameters
or a different calibration raises an error. The packaged pretrained networks
are frozen by default. Gradients
still propagate to the input density. For training use the study scripts
or explicitly make the network parameters trainable. The original general
training loader supports additional ablations. The published L0 checkpoint
contains weights and training metadata. It omits Adam and scheduler state,
so use a separate output directory to train a new model.

## Moving an existing experiment

| Earlier call | Current route |
| --- | --- |
| `cuda_yee.CudaYee`, `run_planes`, `run_edges` | In paper scripts use `from engine import cu`. New programs should prefer `DifferentiableSimulation(grid, operator="hodge", ...)`. |
| `general.solver.Solver` | Same constructor. Propagation, source profiles, Bloch rotation, transverse damping and adjoint come from `torchfdtd.hodge.profiles.ProfiledCUDA`. |
| `prep_cuda`, `general/closure.py`, SiN training class | Existing script imports are retained. Shared model and preparation code ships inside `splg`. |
| `train_sin.py`, `train_tio2.py`, `train3d.py`, `train_closure.py` | Original CLIs. They use the selected engine for field solves and adjoints. Earlier nondispersive scripts retain their original grid adapter and independent power-iteration checks. |
| `gen_data_sin.py`, `general/gen_data.py` | Fine-grid reference solves use the selected engine. Use a fresh output directory per engine to avoid reusing a shard. For only the 48 held-out SiN devices, pass `HELD 0 48 1 --seed-stride 10` to `gen_data_sin.py`. The default stride of one retains the full training split. |
| `general/sin_per_wavelength.py` | Uses the selected engine on both grids. Pass `models/L0` to test the general dielectric model without retraining. Use `--batch-wavelengths 2` to limit device memory. The JSON `valid` mask identifies wavelengths resolved by the general stencil. |
| `design_lens_d4.py` and its distributed version | SPLG handles the lens, symmetry weights and objective. The engine supplies mirror ghosts, time steps and transposes. |
| `dist_yee.py` | The integrated path delegates strip stepping to TorchFDTD. The distributed training layout and density exchange remain study-specific. |

The legacy scripts retain their nm/fs arguments and global geometry.
Set the engine **before importing them**, in a separate process for each
experiment. Their low-level arrays preserve the paper's waveform, taper,
time rounding, plane order and normalization. These functions assume the
caller is reproducing the specified material and calibration. The general
study masks unresolved wavelengths per device as before. Explicitly pass
the general fit in dielectric studies. A 60 nm call without stencils
preserves the historical SiN selection with a warning.

```bash
cd code/general
SPLG_ENGINE=torchfdtd python test_general.py
SPLG_ENGINE=reference python test_general.py
```

The paper scripts were validated with TorchFDTD dd3fecc. With 1.8.0 the
quarter-lens and strip scripts (`d4_yee.py`, `dist_yee.py`) run only with
`SPLG_ENGINE=reference`. See [engine versions](VALIDATION.md#engine-versions).

For PowerShell set `$env:SPLG_ENGINE = "reference"` before the command
and `Remove-Item Env:SPLG_ENGINE` to restore the default. A missing
engine or unrecognized option raises an error. The installed `splg`
material API always targets TorchFDTD. The selector belongs to the paper
scripts only.

The frozen time steppers `code/cuda_yee.py`, `code/yee3d_torch.py` and
`code/general/reference_solver.py` are retained from 6a75cfc. Historical
kernel-specific tests, time-domain figure extraction and some specialized
fine-grid verification paths still use these directly. In particular,
the original TiO₂ 20 nm fit does not pass the new conservative
nondispersive bound. The TiO₂ data generator remains a reference experiment.
Do not use the 60 nm SiN checkpoint for a different material or voxel size.

## Evaluating L0 on the dispersive SiN stacks

L0 has no Lorentz poles. The transfer experiment assigns
the SiN permittivity at one wavelength and reads only that DFT channel.
It repeats this process at all 50 wavelengths. The SiN-specific
model includes the pole dynamics and evaluates the whole
band in one solve. Use the SiN-specific model for broadband SiN design.

From `code/`, generate the 48 held-out structures without the other
432 training structures. Files are keyed by seed. Use a new directory
when changing the split, grid or spectrum.

```bash
export SPLG_ENGINE=torchfdtd
export LH_PERIOD_NM=2400
export LH_LAMBDAS_NM=$(cat lambdas50.txt)
python gen_data_sin.py HELD 0 48 1 --seed-stride 10
python train_sin.py HELD EVAL_SIN --val 48 --eval-only _closure_sin/closure.pt
cd general
python sin_per_wavelength.py models/L0 ../HELD per-wave.json 48 2 --batch-wavelengths 2
```

The last two positional counts select up to 48 held-out stacks and two
additional fine-grid spot checks, each at five wavelengths. For a short
run, generate one stack with `HELD 240 1 1` and pass `1 0` to the
per-wavelength script. The script retains the paper's full spectrum and
warns about the eight wavelengths from 410 to 436.6 nm below 3.5 coarse
cells per wavelength in bulk SiN. Use the 42 entries with `valid=true`
for the resolved-band comparison. Both evaluation paths check the
generator's `meta.json` before loading the data. Resuming generation
also checks the saved physical settings and seed lists. Old shards may
lack some metadata. For these, verify the schedule manually. The
per-wavelength test expects dispersion-corrected fine references.

To compare both engines, run the evaluation steps once per engine
against the same fine references. From `code/general` in the same shell
with the spectrum and period above, run the following.

```bash
for engine in reference torchfdtd; do
  SPLG_ENGINE=$engine python ../train_sin.py ../HELD "sin-$engine" --val 48 --eval-only ../_closure_sin/closure.pt
  SPLG_ENGINE=$engine python sin_per_wavelength.py models/L0 ../HELD "waves-$engine.json" 48 2 --batch-wavelengths 2
done
python compare_sin_transfer.py --reference waves-reference.json sin-reference \
  --torchfdtd waves-torchfdtd.json sin-torchfdtd --output transfer.json
```

The last command uses NumPy. It checks the checkpoint hashes, sequence
of seeds, wavelengths, stack types, common fine-grid scores and differences
between engines. The default expects all 48 seeds. For partial data supply
the exact list, for example `--seeds 240 250 260`. The comparator needs the
metadata written by this version of both evaluation scripts. The supplied
weights and all `eval_raw.npz` array names are unchanged.

## Fitting a different band

From the repository root:

```bash
python code/general/refit.py --dx-nm 50 --minimum-nm 450 --courant 0.40 \
  --indices 1 1.444 2 2.5 --min-ppw 4 --output fit50.json
```

```python
import json
from pathlib import Path
from torchfdtd.hodge import Fit, HodgeGrid

fit = Fit(**json.loads(Path("fit50.json").read_text())["calibration"])
fit.validate(0.05, 0.40, (0.51, 0.65), 2.5)
g = HodgeGrid((32, 32, 64), 0.05, 300, 12, 50, (0.51, 0.65),
              pml=8, courant=fit.courant, fit=fit)
```

Keep the calibration with the coefficients. Fitting uses a sequential
linear program, then checks positive symbols and a whole-zone CFL bound.
The sampled phase errors are diagnostic. The 50 nm example is valid at
n = 2.5 from **500 nm** upwards because the in-medium resolution rule
is tighter than the 450 nm free-space cutoff. This refits only the
dielectric stencil pair. It does not recalibrate a network or pole model.
See [validation and timing](VALIDATION.md) for test conditions and results.
