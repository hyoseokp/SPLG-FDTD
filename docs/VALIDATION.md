# Validation of the TorchFDTD material interface

The tests answer two different questions. Do the same discrete equations
produce the same field and gradient when the engine changes? How accurate
are those equations for a physical experiment? A small answer to the first
question does not imply a small error in the second.

## Reproduce

Follow [the paired install](MIGRATION.md). From the SPLG checkout:

```bash
python -m pytest -q -s tests
python code/validate_physics.py --output physics.json
python code/benchmark_engines.py --output matched.json
python code/validate_yee_adjoint.py --output adjoint-yee.json
```

Baselines are the released TorchFDTD Yee implementation at b0a6ae3
(**A**), the SPLG CUDA solver at 6a75cfc (**B**), and TorchFDTD Hodge
at a0418ae (**C**) for the original measurements. The native kernels
from A are unmodified in C. From 719a301, SPLG explicitly requests the
paper's symmetric CPML profile. This preserves the boundary tables at
10, 20 and 60 nm after the tensor default changed. The Yee adjoint
control uses the project profile for all three engines. The merged
[TorchFDTD dd3fecc](https://github.com/hyoseokp/TorchFDTD/commit/dd3fecc0fdf6c802256a1833ff1ee243ecb95854)
has the same tree as the tested combination of 719a301 and 397b9a2.
That tree passed 441 selected upstream tests and all 34 SPLG tests.
The [merged upstream CI run](https://github.com/hyoseokp/TorchFDTD/actions/runs/48987616106)
passed 2,889 Python tests and 59 UI tests. In the CPU-only environment,
20 SPLG tests passed and 14 tests that require CUDA were skipped.
The 18 Yee control rows reproduced the original losses and derivative
comparisons.
The CUDA reproduction uses a GeForce RTX 5080, Windows, Python 3.11,
PyTorch 2.11.0+cu128, CUDA 12.8 and CuPy 13.6. One GPU was available.
The [method and calibration](https://github.com/hyoseokp/TorchFDTD/blob/dd3fecc0fdf6c802256a1833ff1ee243ecb95854/docs/HODGE.md)
follow [Park & Park, Methods and Supplementary Notes 1–5](https://arxiv.org/pdf/2612.15160v2).

### Engine versions

From `splg` 0.2.0 the package, its tests and the example use
[TorchFDTD 1.8.0](https://github.com/hyoseokp/TorchFDTD/tree/v1.8.0)
(a0b3d52). The section on the [general network V2](#general-network-with-dispersion-v2)
was measured with it. All other tables of this guide were measured at
dd3fecc and were not repeated. With 1.8.0 on one RTX 3060:

* `python -m pytest -q tests` passes (49 tests with CUDA).
* `test_general.py`, `test_bloch.py`, `test_waveguide.py` and
  `test_sin_coarse.py` run and print the values quoted under
  [Research script checks](#research-script-checks).
* `validate_physics.py`, `benchmark_engines.py`, `validate_yee_adjoint.py`
  and `profile_bandwidth.py` call `HodgeSimulation`, which 1.8.0 replaced
  by `DifferentiableSimulation`. They need TorchFDTD dd3fecc.
* `test_d4.py` and the strip runs of `test_dist.py` fail with
  `SPLG_ENGINE=torchfdtd`: `d4_yee.py` and `dist_yee.py` were written
  for the graph replay and the two ghost rows of dd3fecc. Both pass in
  FP64 with `SPLG_ENGINE=reference`. Use dd3fecc or the reference
  engine for the quarter-lens and strip workflows.

The same suite was rerun on one RTX 3060 with TorchFDTD 1.8.2 and with
TorchFDTD main at e998485. 1.8.2 moves the electric transpose of
filtered poles from the tile kernel to plane kernels (2987fab), and main
also the magnetic one (6e5895f); `pole_solver.py` runs through both.
`python -m pytest -q tests` gives the same result with all three:
60 tests pass with CUDA, including the per-pole solver against the engine. The package
therefore accepts TorchFDTD 1.8.x.

[TorchFDTD 1.9.0](https://github.com/hyoseokp/TorchFDTD/tree/v1.9.0) (ee56985)
advances up to four time steps per kernel launch with the same fields bit
for bit, and the Hodge gradients with filtered poles change at rounding
level. On one RTX 3060, `python -m pytest -q tests` again passes 60 tests
with CUDA, including the per-pole solver against the engine. From 0.3.1
the package accepts TorchFDTD 1.8 and 1.9.

## Same operator

Errors are relative L2 unless specified. Zero means the norm of the
difference was zero in this run. FP32 and FP64 have separate tolerances.
Learned comparisons use the released [general L0](../code/general/models/L0)
and [SiN](../code/_closure_sin) checkpoints.

| Experiment | FP32 | FP64 |
| --- | ---: | ---: |
| Native Yee A vs identity control C, worst of the two matched forward cases | 4.27e−7 | 5.53e−16 |
| B vs C, raw field on each matched Yee and Hodge run | 0 | 0 |
| Classical octants, torch vs original preparation kernel | 1.78e−7 | 3.58e−16 |
| Profiled Bloch field, identical octants, lateral damping | 0 | 1.88e−16 |
| Same Bloch solve, adjoint with respect to octants | 0 | 3.29e−16 |
| L0 octants, CPU PyTorch vs CUDA | 3.80e−7 | 5.15e−16 |
| L0 octants, paper preparation vs public package | 0 | 0 |
| L0, paper solver vs public HodgeSimulation, 24 fs | 5.48e−8 | 1.43e−14 |
| Same L0 run, voxel permittivity gradient | 3.64e−7 | 1.49e−15 |
| Same L0 run, worst of 11 parameter gradient tensors | 1.42e−5 | 4.93e−14 |
| Published SiN, independent schedule and material assembly, 20 fs | 0 | 1.06e−14 |
| Same SiN run, density gradient | 1.71e−8 | 1.27e−14 |
| Uniform SiN example, reconstructed vs checkpointed density gradient | 2.08e−6 | 2.69e−15 |
| Classical quadrants, 3D octants and TiO₂ training calls, orders and coefficient gradients | 0 | not run |

A stores interleaved components and updates E with inverse permittivity.
B and C factor it into two square roots on a staggered SoA grid.
The difference from A is consistent with rounding in these products
and field/monitor updates. The independent tests also include different
summation order in material preparation and construction of the complex
DFT weights. Reusing fully prepared tensors isolates the field loop.

The L0 comparison loads the two copies of the same model independently.
It uses a seeded volume of 126×24×24 fine voxels, 8×8×42 coarse cells,
an Ex sheet, a tapered DFT at 530, 650 and 760 nm and 8 CPML cells per
face. Both branches differentiate the sum of squared DFT magnitudes.
The test explicitly enables parameter gradients on both networks.
The CPU test separately checks a rectangular grid and the coherent Ex
power derivative through the network, Cholesky correction and field solve.
The FP64 relative difference from a centered directional difference
(step 1e−5) was 2.21e−8 for permittivity and 8.71e−10 for the weights
of the last convolution. The test also checks the homogeneous limit.

Seed 900012 is a regression case for FP32 edge normals. At one z edge,
the squared norm of the smoothed gradient was about 1.3e−14. Dividing
by this small norm amplified changes in summation order. Separable
averaging and the grouped 3D convolution gave 0.71726 and 0.72820 for
the inverse permittivity. Both gave 0.73914 in FP64 and agreed within
1e−14 at that edge. The L0 CUDA package now shares the grouped convolution
and fused octant calculation used in training. It reuses one smoothed
volume for both quadratures. A match to the paper's FP32 discretization
does not bound physical error.

CPU L0 now forms the classical input in FP64 and casts the octants to
the requested network precision. On the complete 900012 geometry this
reduced the relative L2 difference between the CPU FP32 and FP64 learned
tensors from 3.67e−4 to 2.72e−7. The largest absolute component difference
fell from 0.0538 to 2.60e−6 or less. This costs temporary CPU memory.
CUDA uses the original training precision. For a CPU vs CUDA comparison
of this lattice, use FP64. The relative difference was 1.38e−13.

The uniform SiN comparison uses the [migration example](MIGRATION.md)
and its coherent power objective. Fields were identical through graph
warm-up, capture and replay. The relative gradient error in FP32 grew
to 1.04e−4 with cuDNN TF32 convolutions enabled (maximum absolute
difference 1.75e−8). Disabling TF32 reduced that maximum to 2.84e−10.
The active-plane restriction alone introduced no difference here.
These results compare storage modes **within C**. The separate SiN
test above compares two engines with the same storage mode.

The TorchFDTD tests additionally check the 25 taps at boundaries, phase
speeds, positivity, staggered energy, flux divergence, reciprocal pair
assembly, directional derivatives, coupled pole spectrum, CPML, replay
and segmented gradients. The [long run and kernel report](https://github.com/hyoseokp/TorchFDTD/blob/dd3fecc0fdf6c802256a1833ff1ee243ecb95854/docs/validation/hodge-rtx5080.json)
samples an undriven random positive medium every 100 steps for 60,000
steps. The maximum norm relative to the starting field was 1.14005 in
FP32 and 1.13769 in FP64. This test bounds observed growth. Energy
conservation is tested separately with the staggered quadratic invariant.

### Long-time comparison with the paper solver

[Reference samples](validation/stability-reference.json) and
[integrated samples](validation/stability-torchfdtd.json) record the
same 30 peak field norms. Each backend ran five seeded material cases
with periodic faces and again with Bloch phase (1.1, −0.6) rad. On a
20×20×42 grid we disabled the absorbers and measured the Euclidean
norm every 100 steps in three consecutive 20,000-step windows after
the drive. The largest ratio of any window peak to its first-window
peak was 1.01717. The smallest estimated eigenvalue of K was 0.00423.
The independent power iteration in the reference code gave a maximum
squared CFL ratio of 0.46088. The JSON key `certificate` is inherited
from the original script. A power iteration is a diagnostic estimate.

The cases use classical random dielectric volumes up to n=3.6, three
levels of random Cholesky corrections and one vacuum tensor with
random factors. This deliberately stresses stability beyond the general
fit's n≤3.5 accuracy band. It does not test a trained general model or
establish stability for an arbitrary material or absorbing layer.

## Published general dielectric model

We rebuilt the paper's three held-out sets using the [published L0
checkpoint](../code/general/models/L0) from 3ca702c. The
[per-device results](validation/general-l0-rtx5080.json) include the
checkpoint SHA-256, incident wave counts, valid frequency counts,
refractive indices and separate errors for both engines and the package.
The measurements use one RTX 5080 in FP32, deterministic cuDNN and TF32
disabled. The same model is used for all 60 structures.

| Held-out set | Valid device-frequency pairs | Classical B and C | L0 B, C and package | Fine 20 nm | L0 improves on classical |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen structures in the training distribution | 588 | 23.77% | 6.20% | 7.76% | 19/20 |
| Omitted index interval 2.2–2.5 | 613 | 25.13% | 5.95% | 6.28% | 20/20 |
| Silicon, index 3.48 | 340 | 53.74% | 13.30% | 13.19% | 20/20 |
| All, weighted equally by device | 1,541 | 34.21% | 8.48% | 9.08% | 59/60 |

The maximum measured relative L2 difference in the complex diffraction
orders between the original and integrated solvers was zero, for both
classical and learned inputs. Rebuilding the learned input independently
with `Closure.from_pretrained("general-l0")` also gave zero difference in the
octants and orders. This checks all returned orders before masking. For a
separate check through the public simulation and gradients see
[Same operator](#same-operator).

L0 reduced the mean error by 75.21% relative to the classical 60 nm
calculation. The lattice with seed 900019 was worse, from 13.43% to
15.38%. L0 beat the 20 nm result on 32 of 60 devices and had a slightly
higher mean error on silicon. The 20 nm calculation contributes to the
extrapolated reference, so the comparison to that column is correlated.

### Inputs and error definition

The 60 nm grid has 30×30×56 cells and eight symmetric CPML cells per end.
The period is 1,800 nm and the device height is 1,200 nm. The source and
monitor are at z indices 10 and 46. At Courant number 0.42 the 1,190 steps
span 100.029 fs. We used the original incident profiles and normalized the
two transverse complex amplitudes to a homogeneous silica run. The 10 and
20 nm references use the paper's fine stencils, Courant number 0.45 and
tangential edge averages. We regenerated them with the integrated engine
and paper grading. The 60 nm comparison used TorchFDTD 719a301.

For each of 40 uniformly spaced frequencies spanning 410–1,700 nm, take
the L2 norm of the difference from `(4 o10 − o20) / 3` divided by the
reference norm. The norm combines Ex and Ey and the orders with both
indices from −6 through 6 and transverse wavenumber below 0.999 times
the free-space wavenumber. Average only the wavelengths with at least
3.5 coarse cells per wavelength at the device's highest index. Average
those device means with equal weight. The extrapolation estimates a
continuum solution and has its own discretization error.

### Verify the materials on CPU without reference files

```bash
python code/general/validate_l0.py --cpu-materials --output l0-cpu.json
```

This CPU-only check regenerates geometry from the 60 seeds and runs the
public metric admission checks on the resolved wavelengths. The
[CPU report](validation/l0-materials-cpu.json) was generated with PyTorch
2.15.0+cpu. It also diagonalizes the FP32 octants in FP64, independently
of the admission test. Across 24,624,000 symmetric 3×3 matrices the
smallest eigenvalue was 0.0136817 and the largest was 1.0000237. The
latter exceeds one slightly and is inside the implementation's 1.001
tolerance, which is included in the CFL check. All scales and pair
couplings were finite. No field solves are performed by this command.
With `--precision float64`, the [FP64 material check](validation/l0-materials-fp64-cpu.json)
repeated the same 24,624,000 tests with double precision preprocessing
and CNN arithmetic. The observed range was 0.013681699 to 1.000000078.
The GPU checks below use the saved fine-grid data.

### Regenerate all 60 devices

From the checkout, use an empty DATA directory for a new set. Each fine
solve is saved in a shard, so rerunning the commands can resume a study.

```bash
cd code/general
export SPLG_ENGINE=torchfdtd
python gen_data.py DATA train 900000 20 2
python gen_data.py DATA gap 910000 20 2
python gen_data.py DATA si 920000 20 2
python validate_l0.py DATA --output l0.json --orders public-fp32.npz
python validate_l0.py DATA --precision float64 --output l0-fp64.json --orders public-fp64.npz
```

The split called `train` here uses held-out seeds beginning at 900000.
For a short check, generate the first train shard with `900000 2 2`
and pass `--groups train --count 1` to the validator. It checks the seed
sequence and model tensors, then fails on nonfinite errors or excessive
engine or preparation differences. See also the [inverse-design
timing](#general-dielectric-with-l0).

### Coarse precision on all 60 structures

The optional `--orders` archive contains the unmasked complex
`classical` and public `L0` orders, `seed`, `wavelengths_nm`, `valid` and
`model_sha256`. Each field has shape (60, 40, 2, 13, 13) for the full study.
[FP32](validation/general-l0-rtx5080.json) and
[FP64](validation/general-l0-fp64-rtx5080.json) use the same checkpoint,
fixed complex64 Richardson target and original voxel samples. FP64 promotes
those inputs and computes the material, CNN, fields and DFT in double.
The stored fine references and training weights retain their original
precision.

| Quantity | Classical | L0 |
| --- | ---: | ---: |
| Largest relative B vs C field difference, FP32 | 0 | 0 |
| Largest relative B vs C field difference, FP64 | 1.58e−15 | 1.59e−15 |
| Median relative FP32 vs FP64 field difference, C | 6.15e−6 | 5.25e−6 |
| Largest relative FP32 vs FP64 field difference, C | 8.23e−4 | 8.72e−4 |
| Largest change in mean error on one device, percentage points | 0.00118 | 0.000596 |

The field comparison takes one relative L2 norm over **all** the complex
orders on each device before applying frequency or propagation masks.
Both precisions improved 59/60 device means with L0. Seed 910013,
a tapered lattice, gave the largest FP32 vs FP64 differences for both
methods. The original and integrated engines agreed on this case too.

For this lattice the largest absolute FP32 vs FP64 difference in a
smoothed z-edge inverse permittivity was 0.150. The raw octants before
diagonal rescaling differed by at most 4.13e−7. The large change appears
when the direction of a nearly cancelling gradient enters the edge
average. At z-edge (z, y, x) = (24, 14, 20), the averaged gradient had
norm 2.15e−7 in single and 2.30e−7 in double. Normalization gave squared
z components of 0.4882 and 0.0481 respectively. Holding the CNN and time stepper at FP32 and preparing the
classical input in FP64 reduced the L0 field difference on seed 910013
from 8.72e−4 to 1.86e−6.

```bash
# From code/general, with the same DATA directory
python validate_l0.py DATA --fp64-preparation --output mixed.json --orders mixed.npz
```

The [FP64 preparation run](validation/general-l0-double-preparation-rtx5080.json)
uses the same cast before the CNN in B, C and the public interface.
On all 60 structures it brought the complex fields closer to full FP64.
The median and maximum relative differences were 2.32e−6 and 4.37e−6
for L0, and 1.82e−6 and 4.27e−6 for the classical input. Within that run
the engines agreed exactly. The mean L0 error against the fine reference
still rounds to 8.48%. The accuracy claim here concerns floating-point
agreement with a double calculation on the same coarse grid.

To include the extra precision in a complete inverse step, run this
command from the repository root. The middle entry in `inverse` uses
FP64 classical inputs with FP32 CNN and propagation. Each configuration
compares a matching original solver, integrated engine, public API and
checkpointed adjoint.

```bash
python code/benchmark_engines.py --inverse-only --inverse-model general --compare-preparation --output comparison.json
```

### Independent grating comparison with RCWA

We also ran the original `evaluate.py` using the released weights under
both engine settings. From `code/general`, keep the fine DATA shards above
and use separate result files.

```bash
for engine in reference torchfdtd; do
  SPLG_ENGINE=$engine python evaluate.py models/L0 DATA CASES "$engine.json" held rcwa
done
```

All wave-by-wave held-out metrics and masks were identical between the
two runs. The paper evaluator uses PyTorch's default convolution settings
(TF32 enabled here). Its L0 means were 6.19608%, 5.95207% and 13.30110%.
They agree with the checkpoint's last evaluation at the displayed
precision. The table above uses the separate TF32-disabled validation.

To retain the complex arrays for an independent calculation, run the
following from `code/general` without a PEDS checkpoint.

```bash
for engine in reference torchfdtd; do
  SPLG_ENGINE=$engine python held_orders.py DATA "orders-$engine.npz" L0=models/L0
done
```

The two archives had identical SHA-256 hashes on this machine. They
contain all 60 geometry cuts and complex64 orders for the fine grid,
Richardson extrapolation, classical model and published L0. Computing
all the per-frequency errors again using NumPy complex128 arithmetic
gave a maximum absolute discrepancy of 1.69e−7 from the FP32 results.
The paper's full comparison figure also needs a separate PEDS run.

The [12 grating errors](validation/l0-rcwa-rtx5080.json) were also
identical between engines. The independent reference uses 121 harmonics
in [rcwa1d.py](../code/general/rcwa1d.py). These are relative L2 errors
of **magnitudes** of transmitted electric amplitudes, unlike the
complex-field error on the random structures. Each 400 fs solve uses a
900 nm period, a 420 nm wide and 480 nm tall ridge on silica with air
above, and 15 wavelengths from 1,000 to 1,700 nm. We use s and p at
normal incidence and at 25° in the substrate at 1,500 nm, keeping the
transverse wavevector fixed. The norm covers orders −1, 0 and 1 below
0.97 times the free-space wavenumber and resolved wavelengths.

| Ridge index | Classical 60 nm | L0 60 nm | Fine 20 nm | L0 improves on classical |
| --- | ---: | ---: | ---: | ---: |
| 2.00 | 1.22% | 1.46% | 0.74% | 1/4 |
| 2.40 | 3.41% | 1.99% | 0.76% | 4/4 |
| 3.48 | 11.00% | 3.99% | 1.91% | 4/4 |
| All 12 cases | 5.21% | 2.48% | 1.14% | 9/12 |

The fine grid won all 12 comparisons with L0. At index 2.0 the learned
correction helped only for oblique s polarization. The JSON label
`yee20` is historical. The 20 nm solve uses the fine-grid stencils.

### Oblique incidence on unseen structures

Every [Bloch case](validation/l0-bloch-rtx5080.json) uses a new structure
and random azimuth. At each nominal angle we used two in-distribution
structures and one each from the gap and silicon sets, with two s and
two p drives. The angles are in air at 1,000 nm. The Bloch phase stays
fixed, so the angle changes with frequency. Each reference combines
new 10 and 20 nm results as above. The order mask uses the **shifted**
wavevector and a 0.98 margin on the free-space wavenumber. The incident
order must propagate and the same 3.5-cell resolution rule applies.

| Angle | Valid device-frequency pairs | Classical 60 nm | L0 60 nm | Fine 20 nm |
| --- | ---: | ---: | ---: | ---: |
| 15° | 108 | 45.31% | 10.07% | 11.91% |
| 30° | 108 | 56.04% | 9.58% | 15.93% |
| 45° | 112 | 27.63% | 5.98% | 6.27% |
| 60° | 92 | 38.25% | 5.89% | 10.93% |
| All 16 devices | 420 | 41.81% | 7.88% | 11.26% |

Both engines returned identical error arrays and masks for all 16
devices. L0 improved over classical on 16/16 and over the fine 20 nm
solve on 12/16. Relative amplitude errors can exceed 100%. Silicon
seed 930013 at 30° had a classical error of 144.67% and a learned error
of 21.20%. The metric measures error in complex orders.

```bash
# From code/general
SPLG_ENGINE=torchfdtd python cases.py bloch CASES
for engine in reference torchfdtd; do
  SPLG_ENGINE=$engine python evaluate.py models/L0 DATA CASES "$engine.json" bloch
done
```

### Absorbing boundaries after the source is off

The [FP32](validation/l0-absorber-rtx5080.json) and
[FP64](validation/l0-absorber-fp64-rtx5080.json) runs keep the symmetric
CPML and the same 1,190 driven steps. We then set the source to zero for
60,000 more steps. Each entry below is the largest sampled Euclidean
norm of the six field arrays in the **last 5,000 steps**, divided by the
largest sampled norm in the driven run. Samples are taken every 20 driven
and every 100 undriven steps. These ratios are dimensionless. They do not
measure energy or absorption efficiency.

| Seed | Plain FP32 | Plain FP64 | Classical FP32 | Classical FP64 | L0 FP32 | L0 FP64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 920000 | 0.037596 | 0.037594 | 0.002387 | 0.002387 | 0.002397 | 0.002397 |
| 920001 | 0.006013 | 0.006013 | 0.001179 | 0.001179 | 0.001147 | 0.001147 |
| 910000 | 0.783990 | 0.784050 | 0.029738 | 0.029738 | 0.029704 | 0.029704 |
| 900000 | 0.032758 | 0.032758 | 0.033970 | 0.033970 | 0.033881 | 0.033881 |

All 144 window peaks and 12 end-of-drive ratios matched between B and C
in FP32. The largest absolute difference in FP64 was 1.23e−15 or less.
The plain control uses identity filters and only the classical diagonal
in the paper solver. It is separate from the native TorchFDTD Yee
measurements.

**Late growth in the control.** For seed 910000 the plain ratio initially
fell to 0.02853 and rose to 0.78405 in FP64. In the
[two additional controls](validation/l0-controls-fp64-rtx5080.json),
retaining the classical off-diagonal couplings with identity filters
gave 0.79785. Enabling the nonlocal filters on the diagonal alone gave
0.02973. In this geometry the late growth tracks the filter choice even
when we remove the learned correction and change precision. These runs
cannot establish stability for other structures or longer durations.

Run from `code/general`. The default FP32 and FP64 cases take about
734,000 steps per engine and precision including the drive.

```bash
for engine in reference torchfdtd; do
  export SPLG_ENGINE=$engine
  python test_absorber.py models/L0 --output "decay-$engine.json"
  python test_absorber.py models/L0 --dtype float64 --seeds 910000 920000 920001 900000 \
    --output "decay64-$engine.json"
  python test_absorber.py models/L0 --dtype float64 --seeds 910000 \
    --models identity_octants corrected_diagonal --output "controls-$engine.json"
done
```

### Matched waveguide inputs

We measured all eight devices in [cases.py](../code/general/cases.py).
The core is 2.4 µm long in a 3 × 3 µm cross section with a 480 nm
lateral absorber. Excitation is the input guide's fundamental mode.
The output basis has one mode on the S-bend, two on the coupler and
three on each freeform device. The study covers 11 wavelengths from
1,500 to 1,600 nm and 300 fs.

[Fixed-port checks](validation/l0-fixed-ports-rtx5080.json) solve each
port eigenproblem once for use by both engines. The sources, octants
and projection weights are identical within each pair. Each solver
normalizes against its own straight input guide. There are 231 complex
mode-wavelength amplitudes per method and precision. The table gives
the largest relative L2 difference over the eight devices.

| Material | FP32, all three checks | FP64 straight exit | FP64 device exit | FP64 normalized amplitudes |
| --- | ---: | ---: | ---: | ---: |
| Classical | 0 | 6.71e−16 | 6.99e−16 | 3.27e−16 |
| L0 | 0 | 7.05e−16 | 6.99e−16 | 3.06e−16 |

From `code/general`, run the following commands with fresh output paths.
The fixed-port comparison does not require fine-grid references. The
60 nm directional experiment only uses geometry generated in memory.

```bash
SPLG_ENGINE=torchfdtd python validate_guides.py --output fixed-ports.json
for engine in reference torchfdtd; do
  SPLG_ENGINE=$engine python test_reciprocity_cases.py models/L0 CASES "directions-$engine.json" 60 -- \
    si_coupler si_bend si_free0 si_free1 tio2_free0 tio2_free1 sin_free0 sin_free1
done
```

In the [separate directional runs](validation/l0-guide-direction-rtx5080.json)
each process solves its own port eigenproblems and uses the paper
convolution settings. The largest absolute B vs C difference in the
normalized forward or backward magnitudes was 2.98e−7 for classical
and 1.79e−7 for L0. The fixed-port control above isolates the Maxwell
update from this end-to-end comparison.

The paper script launches each output mode into the flipped geometry,
recomputes its material and normalizes to a separate launch. With
`f = |forward|` and `r = |backward|`, it reports `sqrt(f / r)`.
A very small signal in either direction makes this ratio sensitive.

| Material | Ratio range, all 231 | Range for the 165 with sqrt(fr) ≥ 0.01 | ‖f − r‖₂ / ‖f‖₂, all 231 |
| --- | ---: | ---: | ---: |
| Classical | 0.6063–3.1996 | 0.8881–1.0558 | 3.91% |
| L0 | 0.6438–2.5028 | 0.8889–1.0570 | 3.95% |

The 0.01 threshold is a diagnostic. Both unfiltered ranges and raw
values are retained. The largest L0 ratio came from mode 2 of
`sin_free1` at 1,500 nm with geometric mean magnitude 0.00122.
The directional checks include mirror equivariance, port discretization
and launch normalization. They cannot by themselves establish or
refute reciprocity of a fixed operator.

### Waveguide accuracy against the fine references

The [independent waveguide evaluations](validation/l0-guide-rtx5080.json)
use the modal projection and launch normalization in
[waveguide.py](../code/general/waveguide.py) and [cases.py](../code/general/cases.py).
At each wavelength take the relative L2 error of the vector of complex
mode amplitudes against `(4 a10 − a20) / 3`, then average the 11 errors.
In the two independent FP32 runs the maximum absolute difference
was 1.79e−7 in the relative errors and 4.77e−7 in modal power.
The linked JSON retains both sets of curves. The integrated results
reproduce all eight rows of
[Supplementary Table 11](https://arxiv.org/pdf/2612.15160v2) at its
displayed precision.

| Device | Classical 60 nm | L0 60 nm | Fine 20 nm |
| --- | ---: | ---: | ---: |
| Silicon S-bend | 11.281% | 1.244% | 1.522% |
| Silicon coupler | 0.408% | 3.107% | 0.646% |
| Silicon freeform 1 | 15.779% | 7.616% | 7.897% |
| Silicon freeform 2 | 7.537% | 5.357% | 5.678% |
| Index 2.4 freeform 1 | 3.054% | 1.991% | 2.366% |
| Index 2.4 freeform 2 | 2.329% | 1.816% | 2.506% |
| Index 2.0 freeform 1 | 0.589% | 0.318% | 0.676% |
| Index 2.0 freeform 2 | 0.293% | 0.346% | 0.663% |
| Mean over devices | 5.159% | 2.724% | 2.744% |

L0 reduced the error on six devices compared to the classical input
and on seven compared to the 20 nm solver. Both the coupler and the
second index 2.0 device were already accurate within 0.5% on the
classical grid and got worse with L0. These are nondispersive waveguide
indices, including the `sin_free*` pair. The SiN stack study below
uses dispersive materials.

From `code/general`, use fresh CASES and evaluation outputs for these
runs. Fine reference generation reuses a 10 nm straight-guide launch
on each material platform. In this test both coarse engines see the
same fine files.

```bash
SPLG_ENGINE=torchfdtd python cases.py guide CASES
for engine in reference torchfdtd; do
  SPLG_ENGINE=$engine python evaluate.py models/L0 DATA CASES "guide-$engine.json" guide
done
```

### Transfer to dispersive SiN stacks

L0 sees a different real permittivity at each wavelength.
It runs 50 independent nondispersive problems. The SiN network corrects
the octants and the Lorentz coupling weights for a single broadband
simulation. The two classical baselines differ accordingly. All four
methods use the same 10 and 20 nm dispersive Richardson target and the
same propagating-order mask, including both transverse polarizations.

This three-device check uses a 2400 nm period, a 3840 nm stack and a
600 nm cladding at normal incidence for 130 fs. The table shows the
mean relative error over all 50 wavelengths on a 60 nm grid, with
the 20 nm dispersive error in the final column.

| Seed and stack | Classical per wavelength | L0 | Classical with poles | SiN with poles | 20 nm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 240, single layer | 50.88% | 10.65% | 32.47% | 6.06% | 12.60% |
| 250, mixed | 29.39% | 17.97% | 20.18% | 9.17% | 10.30% |
| 260, 16 layers | 41.42% | 22.17% | 30.60% | 10.08% | 12.81% |
| Three-device mean | 40.56% | 16.93% | 27.75% | 8.44% | 11.90% |
| Mean over the 42 resolved wavelengths | 34.83% | 13.52% | 24.85% | 7.21% | 10.26% |

The FP32 error arrays matched exactly between B and C for both models.
The eight shortest wavelengths fall below the general stencil's 3.5
cells per material wavelength. At five wavelengths on seed 240 the
20 nm per-wavelength solution differed from its 20 nm Lorentz counterpart
by 1.55% to 5.34%. A finite window and the discrete pole approximation
can affect this comparison even before applying the CNN.

Use the [SiN evaluation commands](MIGRATION.md#evaluating-l0-on-the-dispersive-sin-stacks)
with `HELD 240 3 1 --seed-stride 10`, `--val 3` and
`3 1 --batch-wavelengths 2` for these three devices. The full validation
split contains 48 devices.

## General network with dispersion (V2)

This section belongs to `splg` 0.2.0 and TorchFDTD 1.8.0. The
[V2 checkpoint](../code/general/models/V2) has SHA-256
`866a2f04b77be2d2259262bcc1b8f41d7b7c256757a326774634524af3c23fa2`.
All runs used one GeForce RTX 3060, Windows, Python 3.10,
PyTorch 2.10.0+cu126 and CuPy 13.6 in FP32 unless stated.

### Held-out structures against their stored orders

After training, the network was evaluated on 120 structures that it had
not seen: random two-material patterns with a 1.8 µm period and a 1.2 µm
thickness on silica, at normal incidence for 100 fs, with 40 wavelengths
from 410 to 1700 nm, two polarizations and 13 × 13 transmitted orders.
[`general-v2-held-orders.npz`](validation/general-v2-held-orders.npz)
(421 kB) holds the orders of the learned 60 nm solve from that evaluation
for four of these structures. The geometry follows from the seed.

```bash
cd code/general
python validate_v2.py --output held-v2.json
```

The script rebuilds each structure with `Closure.from_pretrained("general")`,
propagates it with the per-pole solver and compares all stored orders. The
difference is the largest absolute difference divided by the largest stored
order. The [record](validation/general-v2-held-rtx3060.json) has both
convolution settings.

| Set | Seed | Media | Error of the stored orders | Difference, TF32 convolutions | Difference, IEEE convolutions |
| --- | ---: | --- | ---: | ---: | ---: |
| Unseen structures | 900000 | air and SiN | 8.39% | 1.13e−4 | 4.41e−4 |
| Unseen structures | 900007 | SiO₂ and HfO₂ | 2.47% | 9.00e−5 | 3.12e−4 |
| Indices left out of the training | 901000 | 1.444 and 2.435 | 3.99% | 3.10e−4 | 9.40e−4 |
| Silicon | 902000 | air and 3.48 | 21.36% | 1.32e−3 | 1.19e−3 |

The agreement is 9.0e−5 to 1.3e−3. It does not reach the 1e−5 expected
of an FP32 solve repeated with identical material tensors. What we know
about the difference:

* On the same RTX 3060, the evaluation code that wrote the stored orders
  (not in this repository) and the package gave identical octants, pole
  strengths and orders on six structures. The difference was zero, so
  the package is not its source.
* The stored orders were computed on another GPU model with TF32
  convolutions, the CUDA default of PyTorch. The orders are sensitive to
  the rounding of the convolutions at this level: on the RTX 3060,
  switching TF32 off changed the four sets of orders by 2.8e−4 to 9.9e−4.
* Forming the classical input in FP64 did not reduce the difference.

We attribute the difference to convolution rounding that depends on the
GPU model. We did not confirm this on the GPU model of the stored orders.
The automated test `test_held_out_orders` accepts 5e−3.

For the error against the references the difference is small. We
regenerated all held-out structures inside the envelope of the stencils
and scored them against the Richardson references of the evaluation,
with the mask of the stored errors (orders with a transverse wavenumber
below 0.98 of the free-space one, valid wavelengths of each structure).
The references are not in this repository, so the
[record](validation/general-v2-held-all-rtx3060.json) documents this run
and cannot be regenerated from the repository alone.

| Held-out set | Structures | Regenerated error | Stored error | Median difference of the orders | Worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen structures in the training distribution | 30 | 3.334% | 3.332% | 1.5e−4 | 4.8e−4 |
| Indices left out of the training, 2.2 to 2.5 | 30 | 5.410% | 5.406% | 2.8e−4 | 8.0e−4 |
| Silicon, index 3.48 | 30 | 10.679% | 10.669% | 6.5e−4 | 1.9e−3 |
| Indices from 3.0 to 3.5 | 25 | 11.42% | 11.40% | 8.4e−4 | 4.5e−3 |

The fourth set of the evaluation has 30 structures with indices up to
3.6 and a stored error of 11.55%. The package rejects the five of them
above 3.5 (seeds 903001, 903003, 903010, 903022 and 903029), where the
stencils are not calibrated.

### Pole cap

`splg.poles.Cap` scales the pole strengths of every edge after the
network. With *L* = 4/Δ*t*², *F* the largest symbol of the stencil of
*K*, *a*₀ the bound of the scheme without poles, *m*₁ the ℓ¹ norm of the
coupling stencil *M* and τ = 0.99:

* λ<sub>o</sub> is the smallest of the Gershgorin row bound, the trace and 1 for every octant tensor.
* *d*<sub>e</sub> is the mean of λ<sub>o</sub> over the octants at edge *e* plus (*F* − 1) times the mean of their diagonal entries along the edge, and at most *F*.
* *c*<sub>e</sub> = *d*<sub>e</sub>τ*F*/(τ*F* − *a*₀*d*<sub>e</sub>) and *r*<sub>e</sub> = *m*₁ Σ<sub>g</sub> |*M*<sub>eg</sub>| *c*<sub>g</sub>.
* σ<sub>e</sub> = Σ<sub>q</sub> *s*<sub>qe</sub>/(τ*L* − ω<sub>q</sub>²), and *s*<sub>qe</sub> is divided by max(1, *r*<sub>e</sub>σ<sub>e</sub>).

The statement is Δ*t*²λ<sub>max</sub>/4 ≤ τ for the complete operator
with its poles, for any octant tensors with eigenvalues in (0, 1] and
any nonnegative strengths. Absorbing layers are outside the statement.
On the 60 nm grid *F* = 1.931, *a*₀ = 0.679, *m*₁ = 1.012 and
*L* = 32.65. This guide gives the statement and numerical checks, not
its derivation.

The checks use the engine's Ritz estimate of the complete operator
(`torchfdtd.hodge.stability.pole_ratio`), which does not use the cap.
A random block pattern of a dispersive medium in air gave, in FP64:

| Medium | Output of V2 | Strengths × 8, no cap | Strengths × 8, capped |
| --- | ---: | ---: | ---: |
| SiN | 0.643 | 1.63 | 0.72 |
| TiO₂ | 0.641 | 1.54 | 0.71 |

With 64 times the strengths of SiN the estimate was 10.5 without the
cap and 0.72 with it. In the material test of a SiN pattern the largest
load *r*<sub>e</sub>σ<sub>e</sub> of the network output was 0.76, so the
cap left it unchanged. The octant eigenvalues of that test were between
0.12 and 1 + 1e−6 in FP32.

### Package checks

| Check | Result |
| --- | ---: |
| Octants and pole strengths of a uniform medium against the medium itself, FP64 | below 1e−10 |
| Octants and strengths, CPU vs CUDA with IEEE convolutions, FP32 | 2.8e−7 |
| Density derivative on CPU in FP64 against a central difference | 6.7e−10 |
| Per-pole solver vs the engine's shared-weight poles, field, FP32 and FP64 | 1.1e−7 and 2.5e−14 |
| Same runs, density gradient | 4.8e−6 and 3.3e−15 |
| Per-pole solver with two dispersive media, transposed run against a central difference, FP64 | 4.6e−10 |

`python -m pytest -q tests` passed 49 tests with CUDA. Without CUDA 28
passed and 21 were skipped. A wheel built from this tree installed into
a separate environment with `torchfdtd` 1.8.0 from PyPI, loaded the
three bundled models and ran `examples/metric.py` on CPU and CUDA.

## Scattering and mesh refinement

[Raw results](validation/physics.json). Normally incident Ey, 520, 580
and 650 nm, 0.42 Courant number, periodic x/y and z CPML. The dielectric
runs use 12×12×72 cells, 700 steps and 12 absorbing layers per face,
then twice each count at 30 nm to preserve physical sizes and time.
A vacuum run defines the incident field. The script removes propagation
phase in the monitor buffers before comparing complex amplitudes.

| Quantity | 60 nm FP32 | 60 nm FP64 | 30 nm FP32 | 30 nm FP64 |
| --- | ---: | ---: | ---: | ---: |
| Fresnel max absolute r error, air to n=1.45 | 0.04928 | 0.04928 | 0.01138 | 0.01138 |
| Fresnel max absolute t error | 0.02452 | 0.02452 | 0.01770 | 0.01770 |
| Max power imbalance | 0.03074 | 0.03074 | 0.01156 | 0.01156 |
| Three-layer TMM max absolute r error | 0.16390 | 0.16390 | 0.04106 | 0.04106 |
| Three-layer TMM relative t error | 0.09620 | 0.09620 | 0.03000 | 0.03000 |
| Grating RCWA propagating-order error | 0.05285 | 0.05285 | 0.01706 | 0.01706 |

The stack is 180/240/180 nm with indices 1.45/2/1.45 in air.
The grating has 720 nm period, 360 nm ridge width, 240 nm height and
index 1.7. The independent TE RCWA calculation uses M=40 and checks
power balance before comparing the −1, 0 and +1 orders.
B and C agreed on each reflection and transmission plane.

For SiN the classical material uses a two-pole discrete fit and symmetric
M. Two SiN/silica periods with 240 nm layers and 600 nm silica cladding
were measured against Sellmeier TMM. The 60 nm relative complex
transmission errors were 0.0699906 and 0.0699914 in FP32 and FP64.
The two engines agreed on those fields. The coupled CFL check for
these poles is a numerical estimate. Recheck every new material.

## Matched field loops

[Raw medians, samples, setup, warm-up and capture](validation/matched-rtx5080.json).
Each row uses one case, one polarization, the same Gaussian-windowed
Ex injection, 60 nm cubic cells, cΔt/h=0.42, periodic x/y, PEC z,
no poles, all monitor pixels and both tangential E components at every
step, at 520, 580 and 650 nm. The pulse is read before the end reflections
return. A uses native fused updates with a separate matched plane source
and raw DFT. B and C fuse these into their electric update. These are
field-loop timings with equivalent observations, excluding UI, reference
normalization, result packaging, mesh construction and host transfers.

The homogeneous n=1.5 run uses 96³ cells and 144 steps (12.104 fs).
The second run uses 96×96×144 cells, a 360 nm n=1.5 film in air and
220 steps (18.493 fs). All implementations share the same tangential
interface averages. B/C Yee set both filters to identity while retaining
their multipass kernels. A has no nonlocal metric. Use the original A
path for standard Yee performance.

CUDA events measure graph replay after an eager warm-up and a checked
replay. Each sample starts with zero fields. Each row is the median
of seven samples. MiB is the peak allocated by PyTorch above the
per-case baseline during replay, including live fields, buffers and
coefficients. It excludes allocator reserves, CUDA context and driver
memory. Small differences on a desktop GPU should be treated as run
variation.

| Domain | Type | Operator | Engine | ms | GCell/s | ns/cell-step | MiB | Logical GB/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bulk | FP32 | Yee | A | 3.857 | 33.027 | 0.0303 | 30.80 | 2774.3 |
| Bulk | FP32 | Yee | B | 6.515 | 19.554 | 0.0511 | 64.90 | 2581.2 |
| Bulk | FP32 | Yee | C | 7.582 | 16.804 | 0.0595 | 41.17 | 2218.1 |
| Bulk | FP32 | Hodge | B | 15.500 | 8.220 | 0.1217 | 64.90 | 1085.0 |
| Bulk | FP32 | Hodge | C | 17.012 | 7.489 | 0.1335 | 41.17 | 988.5 |
| Film | FP32 | Yee | A | 8.083 | 36.122 | 0.0277 | 45.99 | 3034.3 |
| Film | FP32 | Yee | B | 31.217 | 9.353 | 0.1069 | 96.96 | 1234.5 |
| Film | FP32 | Yee | C | 19.783 | 14.758 | 0.0678 | 61.43 | 1948.1 |
| Film | FP32 | Hodge | B | 39.796 | 7.337 | 0.1363 | 96.96 | 968.4 |
| Film | FP32 | Hodge | C | 37.917 | 7.700 | 0.1299 | 61.43 | 1016.4 |
| Bulk | FP64 | Yee | A | 16.825 | 7.572 | 0.1321 | 61.60 | 1272.1 |
| Bulk | FP64 | Yee | B | 29.336 | 4.343 | 0.2303 | 129.80 | 1146.5 |
| Bulk | FP64 | Yee | C | 31.055 | 4.102 | 0.2438 | 82.34 | 1083.1 |
| Bulk | FP64 | Hodge | B | 97.313 | 1.309 | 0.7638 | 129.80 | 345.6 |
| Bulk | FP64 | Hodge | C | 94.370 | 1.350 | 0.7407 | 82.34 | 356.4 |
| Film | FP64 | Yee | A | 47.412 | 6.158 | 0.1624 | 91.97 | 1034.6 |
| Film | FP64 | Yee | B | 72.691 | 4.016 | 0.2490 | 193.92 | 1060.4 |
| Film | FP64 | Yee | C | 78.279 | 3.730 | 0.2681 | 122.85 | 984.7 |
| Film | FP64 | Hodge | B | 215.375 | 1.356 | 0.7377 | 193.92 | 357.9 |
| Film | FP64 | Hodge | C | 216.119 | 1.351 | 0.7402 | 122.85 | 356.6 |

The logical traffic calculation counts 21 words/cell-step for A and
33 for B/C, one visit per field, scale and curl per pass. It omits the
monitor and repeated stencil loads. Caches can make this rate higher
than the DRAM limit. A separate 256 MiB device copy measured 809.55 GB/s
counting reads and writes. A no-op CuPy launch took 8.64 µs of host
enqueue time. **Solver DRAM counters were unavailable**. CUPTI 12.8
returned `CUPTI_ERROR_HARDWARE_BUSY`. The optional
[range profiler](../code/profile_bandwidth.py) is experimental and its
counter readout was not verified on this machine. On a host with available
performance counters, run it in a separate process:

```bash
python code/profile_bandwidth.py --library /path/to/libcupti.so --output dram.json
```

The benchmark uses a fresh CuPy cache and records initialization,
first eager run, capture, timed GPU and synchronized wall samples
separately. A lazily compiled kernel can charge its compilation to the
first eager call. For the first FP32 run, B/C kernel initialization
took 5.48/3.73 s and their eager runs 25.4/32.9 ms. A took 87.2 ms
for initialization and 2.62 s for the first eager run. These costs are
excluded from the steady-state table.

### Accuracy at fixed grid and duration

| Metric | A Yee | B/C identity | B/C Hodge |
| --- | ---: | ---: | ---: |
| Mean absolute phase error over 11 cells of n=1.5, rad | 0.44624 | 0.44624 | 0.00917 |
| Relative complex transmission error vs film TMM | 0.20737 | 0.20737 | 0.02178 |

In the film test C Hodge used 37.92 ms against A's 8.08 ms in FP32.
For the same Hodge operator, C used 61.43 MiB against B's 96.96 MiB.
The savings come from storing only active boundary planes and reusing
curl workspace. Bulk FP32 was slower than B on this run. No uniform
speed advantage is inferred. These measurements do not estimate the
cost at a fixed target error over an entire family of structures.

## Random dielectric and three Yee adjoint implementations

[Field and gradient errors, setup and per-iteration samples](validation/adjoint-yee-rtx5080.json).
This is the shared **Yee** control for A, B and C. All three optimize the same
16×16×8 real logits with εᵣ = 1 + 2 sigmoid(x), embedded in air on z
planes 24 through 31 of a 16×16×56 mesh. The resolution is 60 nm and
cΔt/h = 0.42. Both transverse directions are periodic. The simulation
runs 164 steps (13.786 fs) with a soft broadband Ex sheet on node 14.
All Ex and Ey pixels on node 42 enter the complex DFT at every step,
at 480, 562.759 and 680 nm. The loss is the mean squared complex
distance to 0.10 + 0.07i.

A uses the native indexed spectral observation and block transpose,
without the interpolation and four extra components of a public plane.
Its conjugated result is scaled from seconds to fs. B and C use
identity filters and the same input on each edge component. The table
reports relative L2 differences, using A or B as the denominator as
indicated. Gradients are with respect to all 2048
logits. For all three engines and boundary cases the FP64 directional
derivative agreed with central differences (step 1e−4) to within
2e−9 relative error.

| Type | Ends in z | Field C/A | Gradient C/A | Field C/B | Gradient C/B |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | PEC | 2.47e-06 | 8.3e-07 | 0 | 0 |
| FP32 | CPML × 4 | 2.65e-06 | 5.1e-07 | 0 | 0 |
| FP32 | CPML × 10 | 2.47e-06 | 8.04e-07 | 0 | 0 |
| FP64 | PEC | 4.5e-15 | 1.41e-15 | 0 | 0 |
| FP64 | CPML × 4 | 4.22e-07 | 5.62e-07 | 0 | 0 |
| FP64 | CPML × 10 | 2.45e-10 | 2.34e-10 | 0 | 0 |

PEC is the matched comparison. In the CPML diagnostics all engines
receive the same project grading. B and C close the outer ends with PEC,
whereas A uses its native endpoint treatment. The remaining difference
at four layers falls sharply at ten layers in FP64. In FP32 the small
boundary effect is below the difference in DFT and field arithmetic.

For PEC the following are medians in ms over seven measured iterations
after two warm-ups.
Each sample resets the logits and Adam state. These are small eager
solves, sensitive to CPU overhead. A requests five checkpoints and includes
its native admission checks. B and C replay 16-step chunks through
their low-level edge APIs. Forward includes layout conversion, backward
includes the loss, and wall time includes Adam. Peak MiB counts PyTorch
allocations above the shared input and schedule. The preceding cuBLAS
warm-up allocated 16.25 MiB on the forward and autograd threads.
That persistent workspace, used by A for the block DFT, is listed
separately. The JSON also gives ns per cell-step and GCell/s.

| Type | Engine | Material | Forward | Backward | Adam | Wall | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | A | 0.16 | 35.38 | 69.76 | 0.30 | 108.71 | 2.98 |
| FP32 | B | 0.17 | 28.68 | 85.73 | 0.35 | 114.94 | 11.83 |
| FP32 | C | 0.20 | 35.78 | 78.05 | 0.31 | 112.83 | 8.58 |
| FP64 | A | 0.25 | 37.10 | 74.95 | 0.47 | 112.73 | 5.93 |
| FP64 | B | 0.20 | 29.19 | 84.75 | 0.29 | 112.95 | 23.65 |
| FP64 | C | 0.15 | 32.01 | 85.37 | 0.30 | 116.98 | 17.15 |

## Inverse-design iteration

### SiN with two Lorentz poles

A published SiN model maps 18×72×72 design voxels to a 24×24×52
grid with eight CPML layers per side, two poles and M. Each iteration
runs 256 steps (21.519 fs) and optimizes the coherent zeroth-order
Ex signal at the same three wavelengths. Each repeat resets the design
and Adam state. The same closure, weights, device, precision, active
region, waveform and DFT are used. There is no corresponding A operator
with these learned reciprocal couplings.

Times are in ms. CNN is part of material preparation. Forward includes
material admission in the public row. Backward includes forming the loss
and propagating to density through the network. Wall includes Adam.
The medians of the separate CUDA event intervals need not sum to the
wall median. The first two iterations are recorded separately in JSON.
The reverse rows use one device segment and graph replay. The checkpoint
row is eager. Their timing difference includes both storage policy and
launch overhead.

| Precision | Engine and mode | CNN | Material | Forward | Backward | Adam | Wall | Peak MiB | Gradient vs B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | B reverse | 1.99 | 5.04 | 6.06 | 27.95 | 0.31 | 39.56 | 229.26 | 0 |
| FP32 | C reverse | 1.80 | 4.56 | 7.30 | 26.42 | 0.06 | 38.64 | 228.94 | 3.28e-09 |
| FP32 | C public reverse | 1.76 | 4.90 | 31.65 | 27.26 | 0.05 | 63.99 | 228.94 | 3.38e-09 |
| FP32 | C checkpoint | 2.07 | 5.03 | 70.68 | 249.29 | 0.36 | 325.10 | 221.51 | 6.96e-07 |
| FP64 | B reverse | 46.89 | 50.13 | 13.68 | 56.13 | 0.09 | 120.20 | 453.70 | 0 |
| FP64 | C reverse | 46.63 | 49.55 | 14.54 | 55.58 | 0.09 | 119.77 | 453.04 | 6.07e-18 |
| FP64 | C public reverse | 46.56 | 49.31 | 50.85 | 55.55 | 0.08 | 155.35 | 453.05 | 6.2e-18 |
| FP64 | C checkpoint | 46.57 | 49.16 | 66.79 | 260.50 | 0.09 | 376.19 | 443.00 | 1.3e-15 |

All C exit tensors matched B. The peak absolute field at the reconstructed
zero initial condition was 8.96e−7 (FP32) and 1.70e−15 (FP64). Long-running
or weak-gradient designs should compare the reverse and checkpoint gradients
on their actual support. Storage is dominated by the network and graph
buffers in this small example. The checkpoint run even has a slightly
lower peak here.

### General dielectric with L0

```bash
python code/benchmark_engines.py --inverse-only --inverse-model general --output inverse-l0.json
```

This [second run](validation/inverse-l0-rtx5080.json) uses the released
[L0 weights](../code/general/models/L0), TorchFDTD 719a301, CUDA and
the same 24×24×52 grid, duration, CPML and readout as the SiN timing.
There are no poles or active-region cuts. A 360 nm design layer has
93,312 logits. Its relative permittivity is `1 + (2.2² − 1) sigmoid(logit)`
with 23 coarse cells of air on either side. Source and monitor planes
are at indices 10 and 42. The objective is the negative mean squared
magnitude of the spatial mean of Ex at 520, 580 and 650 nm. It is a raw
signal, without flux normalization. The gradient is with respect to the
design logits. Each row uses the same public material builder to isolate
the effect of the solver. Designs are seeded identically within a
precision. PyTorch can generate different samples across precisions.

Each timing uses the median of seven synchronized iterations after two
warm-up steps. The JSON includes setup, both warm-ups, individual phase
and wall times, nonzero gradient norms and losses. Adam uses a learning
rate of 0.025. The CNN column is included in material time. Peak memory
counts live PyTorch allocations above the pre-setup baseline in MiB.

| Precision | Engine and mode | CNN ms | Material ms | Forward ms | Backward ms | Adam ms | Wall ms | Peak MiB | Gradient vs B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | B reverse | 5.66 | 10.92 | 5.14 | 52.33 | 0.08 | 67.89 | 450.92 | 0 |
| FP32 | C reverse | 5.73 | 10.63 | 5.50 | 50.16 | 0.08 | 66.83 | 442.11 | 6.31e-10 |
| FP32 | C public reverse | 5.67 | 10.32 | 6.22 | 51.39 | 0.07 | 66.79 | 442.11 | 5.58e-10 |
| FP32 | C checkpoint | 6.70 | 12.02 | 52.20 | 212.36 | 0.09 | 281.20 | 424.33 | 1.93e-5 |
| FP64 | B reverse | 140.99 | 147.67 | 12.41 | 107.82 | 0.10 | 267.27 | 885.36 | 0 |
| FP64 | C reverse | 140.25 | 145.78 | 12.32 | 107.63 | 0.09 | 267.89 | 885.12 | 1.31e-18 |
| FP64 | C public reverse | 139.65 | 144.46 | 12.87 | 108.25 | 0.12 | 265.86 | 885.12 | 1.18e-18 |
| FP64 | C checkpoint | 139.76 | 145.63 | 49.84 | 243.09 | 0.11 | 447.28 | 851.00 | 6.64e-14 |

The recorded exit fields and losses agreed exactly across engines within
each precision. The peak residual field after reversal was 7.36e−7 in
FP32 and 1.36e−15 in FP64. The public and reference reverse timings
overlap across repeats. The largest discrepancy in the table compares
checkpointing with reverse reconstruction, two ways of recovering the
forward state for the adjoint. FP64 greatly reduces that discrepancy.
Even the fastest FP64 field loop spends much less time propagating than
the CNN spends constructing the material on this GPU.

## Research script checks

From `code/`, use a fresh output directory per engine. These are bounded
integration checks and do not reproduce the full training or lens studies.

```bash
export LH_LAMBDAS_NM=480,540,630
for mode in reference torchfdtd; do
  SPLG_ENGINE=$mode LH_PERIOD_NM=600 python gen_data_sin.py "fine-$mode" 2 1 --T-fs 55
  SPLG_ENGINE=$mode python design_lens_d4.py _closure_sin/closure.pt "lens-$mode" \
    --H 480 --layers 2 --diam-um 2.4 --margin-um 1.2 --focal-um 1.8 \
    --T-fs 50 --lam 480,540,630 --steps 2 --trace device --check
done
LH_PERIOD_NM=1560 python gen_data_sin.py tinytrain 2 1 --T-fs 65
for mode in reference torchfdtd; do
  SPLG_ENGINE=$mode LH_PERIOD_NM=1560 python train_sin.py tinytrain "train-$mode" \
    --iters 1 --batch 1 --val 1 --width 64 --depth 4 --T-fs 65
done
for precision in float32 float64; do
  LH_PERIOD_NM=960 LH_LAMBDAS_NM=450,540,630 python test_dist.py $precision
done
unset LH_LAMBDAS_NM
for mode in reference torchfdtd; do
  SPLG_ENGINE=$mode python test_sin_coarse.py
  for precision in float32 float64; do
    SPLG_ENGINE=$mode python test_d4.py $precision
    SPLG_ENGINE=$mode python test_d4_dist.py $precision
  done
done
python test_d4_dist_comm.py
python test_focal_weights.py
cd general
SPLG_ENGINE=torchfdtd python gen_data.py tiny-general train 3 1 1
for mode in reference torchfdtd; do
  SPLG_ENGINE=$mode python train.py tiny-general "general-$mode" --iters 1 --batch 1 --every 1 --seed 0
done
python ../../examples/metric.py --general-l0 general-torchfdtd/last.pt
python test_general.py
python test_bloch.py
python test_waveguide.py
for mode in reference torchfdtd; do
  SPLG_ENGINE=$mode python test_stability.py --output "stability-$mode.json"
done
```

* On seed 2, the original and integrated 10 and 20 nm complex order arrays
  had zero relative difference. A one-step training smoke test on a separate
  1.56 µm patch gave identical losses (0.17684692) and all saved parameter
  tensors matched. The same sample was used for training and validation.
  This is a wiring check only.
* For the general pipeline we generated one 10/20 nm shard (seed 3)
  and used the same example for a single gradient update on both engines.
  All eleven saved parameter tensors matched. Reloading the new
  `last.pt` through `Closure.from_pretrained("general-l0", path=...)` gave
  finite fields and a nonzero finite permittivity gradient. This checks
  the training and loading path only. All general-model accuracy estimates
  use the independently published L0 checkpoint.
* With the published SiN model, the quarter-lens objective was 0.28981036,
  then 0.320789 to six decimals for both engines. The second binary
  objective was 0.437237. Both had a 1.6e−3 maximum relative gradient
  discrepancy against the full-domain check. This residual is shared
  with the reference. The two-step experiment does not establish the
  focusing accuracy of a converged physical device.
* Over 714 steps with 1, 2, 4 and 8 **logical** strips, fields and all
  reported single-segment gradients matched the full-domain solve.
  With 3 device or 4 host-record segments, the maximum reported gradient
  discrepancy was 1.3e−5 in FP32 and 3.5e−14 in FP64. Multiple physical
  GPUs and NCCL remain unverified.
* In a 400 fs two-pole test with a 3.84 µm stack, both codes produced
  finite exit amplitudes after 4759 steps. The maximum order norms were
  1.020 and 0.827 for the two random patterns and 1.185 for the solid SiN block.
  The separate CPU check of the optical objective evaluated an ideal
  lens by Rayleigh–Sommerfeld quadrature. At 420 and 670 nm and focal
  lengths from 9 µm to 12.5 mm, the largest reported error against the
  analytic result was 5.8e−5. The folded quarter weights differed from
  direct evaluation on the full symmetric field by at most 5.6e−7.
* For TiO₂, 714 steps and an 80×80 grid on 57 node planes, the unfolded quarter
  differed from the full periodic field by 1.52e−6 in FP32 and 2.92e−15
  in FP64 (relative maximum norm). The largest reported material gradient
  differences were 9.7e−6 and 2.1e−14. For SiN, 1547 steps and a 48×48
  grid on 111 node planes, the field differences were 2.1e−6 and 3.9e−15, and
  gradient differences reached 1.4e−4 and 1.9e−13. These comparisons
  exclude the off-diagonal terms on mirror planes. Both engines reported
  the same discrepancies. Splitting the SiN quarter into 1–4 logical
  strips reproduced the unsplit quarter exactly in both precisions,
  including all seven input gradients. The separate CPU message test
  uses threads to emulate 1–4 ranks. The automated tests also check
  the integrated message packing with two owned rows per rank, both
  staggerings and the two-rank case where both neighbors are the same peer.
* The profiled tests use the original scripts' historical coefficients
  where no fit is specified. The independent Bloch supercell comparison
  was within 6.3e−16. The largest directional derivative discrepancy
  in the damped Bloch tests was 6.7e−10. The 60 nm oblique slab
  |t| errors at 20° and n=2 were 0.0119/0.0078 (s/p). At 40° and n=3.48
  they grew to 0.2045/0.1024. Refining to 20 nm reduced the latter
  to 0.0322/0.0158. These are diagnostic cases, outside the general
  accuracy guarantee of any single stencil.
* In the straight 480×220 nm silicon guide at 1550 nm the mode-solver
  index was 2.4146. The propagation estimates were 2.3926 at 60 nm
  and 2.4118 at 20 nm with 480 nm absorbers. The corresponding SiN
  1000×400 nm values were 1.6406, 1.6400 and 1.6402.
* One random dielectric case in `test_general.py` gave relative errors
  of 0.3393, 0.0580 and 0.0145 at 60, 20 and 10 nm against its
  Richardson reference. The fine-grid errors here are algebraically
  related by extrapolation. This specific test uses the classical model.

## Remaining work

Measure actual DRAM traffic when counters are available. Check the
strip protocol on multiple physical devices and compare launches
on other architectures. Validate any new pole fit separately, extend
the project adapter to more source and boundary families only after
transpose checks, and check calibration against additional materials.
The original narrow stencils are still
available through the native TorchFDTD solver.
