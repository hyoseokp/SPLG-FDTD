# Using SPLG materials with TorchFDTD

This branch separates the learned material from the Maxwell calculation.
The Python integration is experimental. Compare a new problem against a
finer mesh, check reversal error on the design support, and keep the exact
model weights and stencil calibration with the experiment.

## Install the pair

Start in a clean environment with a compatible PyTorch build. The commands
pin the first TorchFDTD main revision containing [PR #4](https://github.com/hyoseokp/TorchFDTD/pull/4),
including the symmetric paper CPML option. The 1.5.0 and 1.6.0 tags predate
this module. The last two Git commands select the SPLG integration from
[PR #1](https://github.com/hyoseokp/SPLG-FDTD/pull/1). Skip those two
commands if the SPLG checkout already includes this package.

```bash
git clone https://github.com/hyoseokp/TorchFDTD
git -C TorchFDTD checkout --detach 209d9225bc32ae1c2b3e9791fa4af3c648ccaf59
git clone https://github.com/hyoseokp/SPLG-FDTD
cd SPLG-FDTD
git fetch origin refs/pull/1/head
git checkout --detach FETCH_HEAD
python -m pip install -e ../TorchFDTD
python -m pip install -e ".[test]"
python examples/metric.py
python examples/metric.py --general --device cpu
```

Classical and general dielectric calculations support CPU PyTorch.
The SiN closure and the paper scripts require CUDA PyTorch and CuPy.
For a CUDA 12 setup, use

```bash
python -m pip install -e "../TorchFDTD[cuda-kernels]" -e ".[cuda,test]"
python examples/metric.py --general --device cuda
python examples/metric.py --sin
python -m pytest -q -s tests
```

The distributions are `torchfdtd` and `splg-fdtd`. The Python imports are
`torchfdtd` and `splg`. Matplotlib is needed for figure scripts. Use FP32
or FP64 for propagation. FP16, BF16 and automatic mixed precision are
outside the tested path.

## General dielectric calculation

The source tree and wheel include the [L0 model](../code/general/models/L0)
trained for 4,000 iterations on 168 random structures. No download or
training step is needed. The [60-device comparison](VALIDATION.md#published-general-dielectric-model)
and [inverse-design benchmark](VALIDATION.md#general-dielectric-with-l0)
use these weights. This example differentiates a raw exit signal
with respect to every fine permittivity voxel.

```python
import torch
from splg import Closure
from torchfdtd.hodge import HodgeSimulation

net = Closure.from_pretrained("general")
z = torch.linspace(-1, 1, 90)
eps = (1 + 1.8 * torch.exp(-12 * z.square()))[None, :, None, None]
eps = eps.expand(1, 90, 24, 24).clone().requires_grad_()
material = net(eps)
grid = material.grid(120, (0.52, 0.58, 0.65), source_z=7, monitor_z=23, pml=4)
t = torch.arange(grid.steps, dtype=eps.dtype) - 32
pulse = torch.cos(2 * torch.pi * grid.courant * grid.dx * t / 0.58) * torch.exp(-(t / 10)**2)
field = HodgeSimulation(grid, pulse, chunk=12).run(metric=material.metric)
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
python examples/metric.py --general /path/to/run/last.pt
```

### Reducing cancellation on symmetric interfaces

On nearly symmetric lattices, normalizing a small spatially averaged
gradient can amplify FP32 roundoff. To keep the CNN, propagation and
returned tensors in FP32 while forming the classical input in FP64, use
the following call in place of `material = net(eps)`.

```python
material = net(eps, preparation_dtype=torch.float64)
```

This is opt-in on CUDA, where L0 normally uses the input precision to
reproduce training. It is the default for L0 on CPU. The casts preserve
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
from torchfdtd.hodge import HodgeSimulation, CUDAOptions

# Use full FP32 convolutions for gradient comparisons.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
net = Closure.from_pretrained("sin").cuda()
rho = torch.full((1, 18, 24, 24), 0.4, device="cuda", requires_grad=True)
material = net(rho)
grid = material.grid(256, (0.52, 0.58, 0.65))
t = torch.arange(grid.steps, device=rho.device, dtype=rho.dtype) - 32
wave = torch.cos(2 * torch.pi * grid.courant * grid.dx * t / 0.58) * torch.exp(-(t / 10)**2)
sim = HodgeSimulation(grid, wave, engine="cuda", chunk=12)
field = sim.run(metric=material.metric, poles=material.poles)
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
field = sim.run(metric=material.metric, poles=material.poles, cuda=options)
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
device record storage. Inspect [the engine notes](https://github.com/hyoseokp/TorchFDTD/blob/209d9225bc32ae1c2b3e9791fa4af3c648ccaf59/docs/HODGE.md)
for units, memory formulas, CFL checks and unsupported combinations.

## Input conventions

| Entry point | Input and weights | Geometry |
| --- | --- | --- |
| `Closure()` | Relative permittivity, no learned parameters | Entire 20 nm voxel volume, including padding. Three voxels along each axis form a 60 nm cell. |
| `Closure.from_pretrained("general")` | Bundled `code/general/models/L0/last.pt`. Input is relative permittivity. | Same as classical with at least 15 fine voxels per lateral axis for the CNN padding. |
| `Closure.from_pretrained("general", path="run/last.pt")` | Override L0 with a general checkpoint containing `net`, `args` and `stencils`. | Same as L0. Use the supplied general 0.42 pair and a standard network. |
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
1 ≤ n ≤ 3.5. The DFT is complex (batch,frequency,2,ny,nx) on Ex and Ey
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
| `cuda_yee.CudaYee`, `run_planes`, `run_edges` | In paper scripts use `from engine import cu`. New programs should prefer `HodgeSimulation.run`. |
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

The general model has no Lorentz poles. The transfer experiment assigns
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
