# SPLG-FDTD: a structure-preserving learned Maxwell grid

Code for **"Structure-preserving learned Maxwell solvers for three-dimensional inverse design"** by H. Park and Y. Park. The paper with its Supplementary Information is in [`paper/SPLG-FDTD.pdf`](paper/SPLG-FDTD.pdf).

SPLG-FDTD is a full-wave FDTD solver on a coarse 60 nm grid that is as accurate as a fine grid for silicon-nitride stacks, because it learns only what the coarse grid gets wrong. The discrete curl stays exact. A convolutional network corrects the metric (the Hodge operator) through Cholesky factors, so every output of the network keeps discrete Gauss laws, energy conservation, time reversibility and an exact discrete adjoint. Octant tensors are capped at the vacuum eigenvalue, which keeps the time step stable (CFL spectral radius 0.784 on held-out stacks).

| | value |
|---|---|
| Cell updates against a 20 nm grid | **75.6 times fewer** |
| Error of the transmitted diffraction orders on 48 unseen SiN stacks | **8.3 %** (classical 60 nm 20.4 %, dispersion-corrected 20 nm 13.0 %, 10 nm 3.2 %) |
| One lens-design iteration | 1.90 s against 124 s on the 20 nm grid (65 times cheaper) |
| Designed lenses, verified on a 20 nm grid | better than classical-grid designs in 12 of 12 matched pairs |

![Figure 1](docs/figures/fig1_concept_master.png)

## How it works

1. **Exact topology.** The fields live on the edges and faces of a Yee cell. The curl *C* and its transpose only add the four values around a face or an edge with signs ±1, with no lengths in them, so they carry no discretization error at any grid size.
2. **A wider metric stencil.** The diagonal Hodge of the standard Yee grid gives a 14 % phase-velocity error in SiN at 60 nm. Fixed 25-point stencils *K*<sub>0</sub>, *N*<sub>0</sub> bring it to 0.22 %.
3. **Sub-cell structure through octant tensors.** Each node owns eight octant permittivity tensors (anisotropic subpixel smoothing of the 20 nm voxels inside the cell: arithmetic mean of the permittivity parallel to the interface, harmonic mean normal to it). A 3D CNN with 453,171 parameters reads a 4×4×4 voxel window and the 48 classical tensor entries and corrects their Cholesky factors: *T*′ = (*L* + Δ*L*)(*L* + Δ*L*)<sup>T</sup>. Two Lorentz poles with a symmetric coupling stencil *M* keep the dispersion of SiN passive.
4. **Assembly.** *K* = *S K*<sub>0</sub> *S* + *O*, with *S* the learned diagonal and *O* the learned couplings of the octants.
5. **Training through the solver.** The network is trained end to end through 1,547 steps of the 60 nm solver against Richardson-extrapolated references, (4 *o*<sub>10</sub> − *o*<sub>20</sub>)/3, on 432 random stacks. The gradient comes from time-reversed field reconstruction, which records only the boundary planes.

## Figures

| | |
|---|---|
| ![](docs/figures/fig2_dispersion.png) | ![](docs/figures/fig3_accuracy.png) |
| ![](docs/figures/fig4_cost.png) | ![](docs/figures/fig5_design.png) |
| ![](docs/figures/fig6_focus.png) | ![](docs/figures/fig7_layers.png) |
| ![](docs/figures/fig8_scaling.png) | |

## Field videos

Fields above the exit plane are each solver's exit field propagated by the angular spectrum onto a common 10 nm display grid, so every panel has the same resolution and differs only in the solver. Click a title for the MP4.

**[Held-out stack 240, 420 nm](docs/videos/stack_fields_420nm.mp4)**: reference (Richardson 10/20 nm), learned 60 nm and classical 60 nm (top) and their differences from the reference on a 0.3× colour range (bottom). Relative error above the exit plane: 8% learned, 45% classical. This stack has the largest classical–learned gap of the 48 held-out stacks.

![stack 240 at 420 nm](docs/videos/stack_fields_420nm.gif)

**[Designed lenses on the fine grid](docs/videos/lens_design_pair.mp4)**: 16-layer lenses (D = 10 µm, H = 3.84 µm), one designed on the classical 60 nm model and one on the learned grid, each as predicted by its model and as recomputed on the 20 nm grid. The classical design focuses at the predicted position but its axial peak at 425 nm is 24% weaker than predicted; the learned design keeps its predicted focus to within 3%.

![lens design pair](docs/videos/lens_design_pair.gif)

**[Pulse through 30.7 µm of SiN grating, 550 nm](docs/videos/pulse_race_550nm.mp4)**: a 14 fs pulse on the reference, the learned grid and the classical model, with the reference envelope peak dashed. Both 60 nm models use dispersion-optimized stencils, so the classical pulse is only 4.9 fs early and the learned one 1.7 fs; the large classical errors above come from sub-cell scattering, not propagation speed.

![pulse race at 550 nm](docs/videos/pulse_race_550nm.gif)

## Repository layout

| folder | contents |
|---|---|
| [`code/`](code) | solver, data generation, training, lens design and evaluation, tests, figure scripts |
| [`code/general/`](code/general) | random dielectric structures, oblique incidence, waveguide devices and the comparison with PEDS |
| [`code/_closure_sin/`](code/_closure_sin) | trained SiN correction network (`closure.pt`) and its training arguments |
| [`paper/SPLG-FDTD.pdf`](paper/SPLG-FDTD.pdf) | the paper and its Supplementary Information |
| [`paper/figdata/`](paper/figdata) | the records every figure is drawn from |
| [`docs/figures/`](docs/figures) | rendered figures |

Key modules in `code/`:

| module | role |
|---|---|
| `cuda_yee.py` | fused CUDA kernels (NVRTC via CuPy): leapfrog update with octant tensors, *K*<sub>0</sub>/*N*<sub>0</sub> stencils, Lorentz poles, CPML, discrete adjoint |
| `train_sin.py` | the correction network (`ClosureSiN`), the classical coarse model and training through the solver |
| `sin.py` | SiN/SiO<sub>2</sub> layout, discrete Lorentz-pole fit of the Luke et al. Sellmeier, random stacks |
| `d4_yee.py`, `dist_yee.py` | D4 quarter solver with mirror ghosts; strip decomposition over several GPUs |
| `gen_data_sin.py` | 20 nm and 10 nm reference data |
| `design_lens_d4.py`, `design_lens_d4_dist.py` | lens inverse design on the learned grid, one GPU or several |
| `verify_lens_d4.py`, `lens_metrics.py` | fine-grid verification and lens metrics |
| `lens_eval.py` | isolated-aperture Rayleigh-Sommerfeld focus |
| `figstyle.py`, `fig*.py` | figure style and the figures of the paper |

Modules in `code/general/`, which use the kernels above unchanged:

| module | role |
|---|---|
| `solver.py` | solver for any lossless dielectric volume: arbitrary source profiles, Bloch-periodic or absorbing lateral faces, discrete adjoint, classical 60 nm model |
| `closure.py` | the correction network, which reads the permittivity itself and gives zero correction in homogeneous media |
| `structures.py`, `gen_data.py` | random structures of refractive index up to 3.6 and their 20 nm and 10 nm reference data |
| `train.py` | training through the solver |
| `cases.py`, `waveguide.py` | oblique incidence and waveguide devices (couplers, bends, freeform regions), guided modes, mode source and modal amplitudes |
| `evaluate.py`, `rcwa1d.py` | errors on unseen structures, unseen indices and silicon, under oblique incidence, for waveguides and against rigorous coupled-wave analysis |
| `peds.py`, `run_peds.py` | physics-enhanced deep surrogate ([Pestourie et al., 2023](https://doi.org/10.1038/s42256-023-00761-y)) trained on the same data, with its parameter sweep |
| `held_orders.py` | diffraction orders and errors of all models on the same test structures |
| `sin_per_wavelength.py` | the same network on the held-out SiN stacks, one run per wavelength |
| `fit_stencils.py`, `k0n0_60_0.42.json` | stencils for media of index 1 to 3.5 with the stability bound |

## Quick start

Requirements: an NVIDIA GPU, Python 3.10, PyTorch with CUDA (tested 2.10 / CUDA 12.6), CuPy 13, NumPy, SciPy and Matplotlib. The fine-grid references of some tests call [TorchFDTD](https://github.com/hyoseokp/TorchFDTD).

```bash
cd code
export LH_LAMBDAS_NM=$(cat lambdas50.txt)   # the 51 design wavelengths
python test_d4.py                            # quarter solver against the full cell (agreement about 1e-15 in float64)
python test_prep_sin.py                      # kernels against torch references
```

On Windows with a non-ASCII user name, NVRTC fails to decode its log from the default temp folder; set `TEMP`, `TMP` and `CUPY_CACHE_DIR` to an ASCII path first.

### Pipeline

```bash
# 1. reference data (20 and 10 nm, 51 wavelengths)
python gen_data_sin.py DATA 0 480
# 2. train the correction network (one GPU, or torchrun --nproc_per_node 4)
python train_sin.py DATA RUN --iters 4000 --batch 8 --val 48 --width 64 --depth 4 --eq 0.1
# 3. design a lens on the learned 60 nm grid (or use _closure_sin/closure.pt)
python design_lens_d4.py RUN/closure.pt LENS --material sin --layers 16 --H 1920 --diam-um 10 --focal-um 5.10
# 4. verify it on fine grids
python verify_lens_d4.py LENS --richardson
python lens_metrics.py LENS
```

Random dielectric structures, waveguides and PEDS:

```bash
cd code/general
python test_general.py                       # solver, adjoint and network checks; also test_bloch.py, test_waveguide.py, test_stability.py
# 1. reference data: 168 training structures, then 20 test structures of each kind
python gen_data.py DATA train 0 58 2
python gen_data.py DATA train 60 110 2
python gen_data.py DATA train 900000 20 2    # unseen structures
python gen_data.py DATA gap 910000 20 2      # unseen indices, 2.2 to 2.5
python gen_data.py DATA si 920000 20 2       # silicon
python cases.py bloch CASES                  # oblique incidence
python cases.py guide CASES                  # waveguide devices
# 2. train the correction network and evaluate it
python train.py DATA RUN --iters 4000
python evaluate.py RUN DATA CASES eval.json
# 3. train PEDS on the same data and compare on the same test structures
python run_peds.py DATA peds
python held_orders.py DATA orders.npz learned=RUN peds=peds/corrected_0
```

`held_orders.py` takes a folder as a PEDS run if its path contains `peds` in lower case.

The reference data set and the design runs are not in this repository, except the few records the figures need (`runs_pod/`, `tmp/`).

## Reproducing the figures

```bash
cd code
for f in fig1_concept_master fig2_dispersion fig3_accuracy fig4_cost fig5_design fig6_focus fig7_layers fig8_scaling; do python $f.py; done
```

Figures are written to `paper/manuscript/figures` from the records in [`paper/figdata`](paper/figdata), [`runs_pod`](runs_pod) and [`tmp`](tmp), each with a provenance record (`*_provenance.json`) holding the SHA-256 of the generator, the style module and every input.

## Related

- [TorchFDTD](https://github.com/hyoseokp/TorchFDTD): GPU FDTD with tiled adjoints by time-reversed reconstruction, used for the fine-grid references and benchmarks. H. Park and Y. Park, Inverse design of large-scale freeform meta-optics by breaking the memory wall of full-wave simulation, [arXiv:2609.30039](https://arxiv.org/abs/2609.30039) (2026).

## License

MIT, see [LICENSE](LICENSE).
