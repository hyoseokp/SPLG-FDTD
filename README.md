# SPLG-FDTD: a structure-preserving learned Maxwell grid

[![arXiv](https://img.shields.io/badge/arXiv-2612.15160-b31b1b.svg)](https://arxiv.org/abs/2612.15160)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25126994.svg)](https://doi.org/10.5281/zenodo.25126994)

Code for **"Structure-preserving learned Maxwell solvers for three-dimensional inverse design"** by H. Park and Y. Park. The paper with its Supplementary Information is on arXiv ([2612.15160](https://arxiv.org/abs/2612.15160)).

The code and data of the paper are archived on Zenodo ([doi:10.5281/zenodo.25126994](https://doi.org/10.5281/zenodo.25126994)): this repository at tag [v1.0.0](https://github.com/hyoseokp/SPLG-FDTD/tree/v1.0.0), the reference diffraction orders, the trained networks, the lens layouts and exit fields, and the source data of the figures. To reproduce the paper, use that archive or tag. Later versions run on TorchFDTD by default; `SPLG_ENGINE=reference` selects the solver used for the paper.

If you use SPLG-FDTD in research, please [cite the paper](https://arxiv.org/abs/2612.15160). If it is useful to you, a GitHub star helps other researchers find it.

## Experimental TorchFDTD integration

The default training and D4 lens workflows now use TorchFDTD for the
Maxwell steps and discrete adjoint. The Python package `splg` (0.3.1)
builds the material. `Closure.from_pretrained("general")` loads the
[general network V2](code/general/models/V2), one network for dielectrics
with and without dispersion, on CPU or CUDA. The two networks of the paper
keep explicit names: `Closure.from_pretrained("general-l0")` for the
[L0 dielectric CNN](code/general/models/L0) on CPU or CUDA and
`Closure.from_pretrained("sin")` for the SiN model on CUDA. All three
ship with the package. `Closure()` builds classical octants without a
network. The original solvers are retained for comparison.

* [Guide for AI agents](AGENTS.md)
* [Install the two packages and migrate a study](docs/MIGRATION.md)
* [Run an end-to-end density gradient](examples/metric.py)
* [Regenerate held-out structures of the general network V2](docs/VALIDATION.md#general-network-with-dispersion-v2)
* [Check L0 materials on CPU without generating reference fields](docs/VALIDATION.md#verify-the-materials-on-cpu-without-reference-files)
* [Reproduce the L0 result on 60 held-out structures](docs/VALIDATION.md#published-general-dielectric-model)
* [Check numerical parity, convergence and matched GPU costs](docs/VALIDATION.md)

## General network with dispersion (V2)

V2 is the second general network of this repository. It is not described
in the paper, whose results follow in the next section and use L0.

One network corrects the 60 nm grid for lossless dielectrics with and
without dispersion. Every medium is a permittivity at infinite frequency
plus four lossless Lorentz poles at frequencies shared by all media
(150, 230 and 320 nm, and 40 µm). A medium without dispersion has zero
pole strengths. The package holds fits for SiO<sub>2</sub>, SiN,
Al<sub>2</sub>O<sub>3</sub>, HfO<sub>2</sub> and TiO<sub>2</sub> (from
420 nm), valid from 410 to 1700 nm.

* **Input.** For every 20 nm voxel the network reads the logarithm of the permittivity at infinite frequency and at 450, 650 and 1300 nm. Four equal values mean a medium without dispersion. For every node it reads the 48 entries of the classical octant tensors.
* **Output.** For every node it gives 48 corrections of the Cholesky factors of the octant tensors, as L0 does, and 24 scales of the pole strengths. The scale of an edge is shared by its four poles, so each medium keeps the shape of its dispersion. In uniform media the corrections vanish and the scales equal 1.
* **Stability with poles.** A cap on the pole strengths of every edge bounds the complete scheme with its Lorentz poles: Δ*t*²*λ*<sub>max</sub>/4 ≤ 0.99 for every output of the network. The statement of the paper covered the scheme without poles. The cap, its bound and the numerical checks are in the [validation guide](docs/VALIDATION.md#pole-cap).
* **Grid.** The time step is 0.35 Δ*x*/*c* on the 60 nm grid, with the stencils of [`k0n0_60_0.35.json`](code/general/k0n0_60_0.35.json) for indices from 1 to 3.5.
* **Training.** 2,000 random structures of two materials (30 % both without dispersion, 45 % one with dispersion, 25 % both with dispersion), 6,000 iterations of 16 structures, through all time steps of the 60 nm solver against Richardson-extrapolated references. The network has 4.7 × 10<sup>5</sup> parameters. The training code of V2 is not in this repository. The package holds the network and everything needed to use it.

Mean error of the transmitted diffraction orders of **V2**, 30 structures per set, none of them used in training:

| test set | classical 60 nm | PEDS 60 nm | **learned 60 nm (V2)** | 20 nm grid |
|---|---|---|---|---|
| unseen structures, with and without dispersion | 14.4 % | 9.1 % | **3.3 %** | 5.0 % |
| indices left out of the training (2.2 to 2.5) | 35.5 % | 14.1 % | **5.4 %** | 10.6 % |
| silicon (index 3.48) | 55.3 % | 24.5 % | **10.7 %** | 12.3 % |
| indices from 3.0 to 3.6 | 64.0 % | 23.6 % | **11.6 %** | 15.7 % |

On 48 unseen SiN/silica stacks the error of V2 is 4.9 % (classical 60 nm 14.6 %, 20 nm grid 9.9 %). PEDS was trained on the same structures. The classical column is the classical model of the paper at the time step of V2: subpixel-smoothed octant tensors, rescaled by a congruence to the smoothed permittivity of every edge, with averaged pole strengths. The input of V2 is the same model without the congruence (`splg.dispersive.classical`); its errors on the four sets are 21.1 %, 81.6 %, 116 % and 121 %. Indices above 3.5 lie outside the envelope of the stencils, and the package rejects them.

The package regenerates these orders: on one RTX 3060 the errors of the first three sets come out as 3.33 %, 5.41 % and 10.68 %, and as 11.4 % on the 25 structures of the fourth set with indices up to 3.5 ([record](docs/validation/general-v2-held-all-rtx3060.json)).

## Results from the paper

The numbers below describe the published experiments
([arXiv:2612.15160](https://arxiv.org/abs/2612.15160)), with the L0 and
SiN networks. The paired-engine measurements are reported separately in
the validation guide.

SPLG-FDTD is a full-wave FDTD solver on a coarse 60 nm grid. On a Yee grid the discrete curl is exact at any spacing, and the entire spatial discretization error arises in the metric (Hodge) operators. SPLG-FDTD keeps the curl and lets a convolutional network correct the electric metric through Cholesky factors. In lossless, nondispersive media the discrete Gauss laws, energy conservation, time reversibility, stability at a fixed time step and an exact discrete adjoint therefore hold for every output of the network. With the [general network V2](#general-network-with-dispersion-v2), a cap on the pole strengths extends the stability bound to media with lossless Lorentz poles, again for every output.

The network is trained on random dielectric structures with refractive indices up to 3.0. Mean error of the transmitted diffraction orders:

| test set | classical 60 nm | PEDS 60 nm | **learned 60 nm** | 20 nm grid |
|---|---|---|---|---|
| 20 unseen structures | 23.8 % | 14.2 % | **6.2 %** | 7.8 % |
| 20 structures with indices left out of the training (2.2 to 2.5) | 25.1 % | 13.9 % | **6.0 %** | 6.3 % |
| 20 silicon structures (index 3.48) | 53.7 % | 38.0 % | **13.3 %** | 13.2 % |

The classical model uses anisotropic subpixel smoothing and the same dispersion-optimized stencils, and the 20 nm grid is dispersion-corrected too. PEDS is a physics-enhanced deep surrogate ([Pestourie et al., 2023](https://doi.org/10.1038/s42256-023-00761-y)) that we trained on the same structures. The learned network also lowers the error in all 16 cases of oblique incidence that we tried and in a silicon S-bend (11.3 % to 1.2 %). Where the classical model is already accurate it can do harm, as in a silicon directional coupler (0.4 % to 3.1 %).

| inverse design | |
|---|---|
| Cell updates against a 20 nm grid | **76 times fewer** |
| One lens-design iteration | 1.90 s against 124 s on the 20 nm grid (**65 times cheaper**) |
| 350 iterations of a 16-layer lens | 11 min against 12 h on one GPU; objective on the 20 nm grid 0.709 to 0.716, against 0.721 when optimized directly on that grid (**within 2 %**) |
| 14 SiN lenses designed on the learned grid | band-averaged focal intensity on the fine grid within 0.02 of the prediction |
| 13 SiN lenses designed on the classical model | all over-predicted, by up to 0.10 |
| Matched pairs, recomputed on the fine grid | the learned design is better in 12 of 12 |

For the lenses the network was trained on SiN stacks, including the dispersion of SiN. On 48 unseen stacks its error is 8.3 % (classical 60 nm 20.4 %, 20 nm grid 13.0 %).

![Figure 1](docs/figures/fig1_concept_master.png)

## How it works

1. **Exact topology.** The fields live on the edges and faces of a Yee cell. The curl *C* and its transpose only add the four values around a face or an edge with signs ±1, with no lengths in them, so they carry no discretization error at any grid size.
2. **A wider metric stencil.** At 3.5 cells per wavelength the diagonal metric of the standard Yee grid gives a phase-velocity error of up to 13 %. One pair of fixed 25-point stencils *K*<sub>0</sub>, *N*<sub>0</sub>, fitted jointly for indices from 1 to 3.5, keeps it below 0.4 %.
3. **Sub-cell structure through octant tensors.** Each node owns eight octant permittivity tensors (anisotropic subpixel smoothing of the 20 nm voxels inside the cell: arithmetic mean of the permittivity parallel to the interface, harmonic mean normal to it). A 3D CNN with 4.5 × 10<sup>5</sup> parameters reads the permittivity in a 4×4×4 voxel window and the 48 classical tensor entries and corrects their Cholesky factors: *T*′ = (*L* + Δ*L*)(*L* + Δ*L*)<sup>T</sup>. The correction vanishes in uniform media, and every tensor is capped at its value in vacuum.
4. **Assembly.** *K* = *S K*<sub>0</sub> *S* + *O*, with *S* the learned diagonal and *O* the learned couplings of the octants. *K* is symmetric and positive for every output of the network, and the cap and the bounds on the two stencils keep the time step stable.
5. **Training through the solver.** The network is trained end to end through all time steps of the 60 nm solver with the exact discrete adjoint, on 168 random structures against Richardson-extrapolated references, (4 *o*<sub>10</sub> − *o*<sub>20</sub>)/3. This takes 80 minutes on one RTX 5080.
6. **SiN lenses.** Two Lorentz poles with a symmetric coupling stencil *M* add the dispersion of SiN and keep the medium passive. The network for the lenses is trained on 432 SiN stacks. With its stencils, too, the stability condition on *K* and *N*<sub>0</sub> is proven for every output. The proof does not include the poles, so the largest eigenvalue of the complete scheme was computed for each of the 27 lenses: Δ*t*²*λ*<sub>max</sub>/4 = 0.79, below the limit of 1. The design gradient comes from time-reversed field reconstruction, which records only the boundary planes. In the general network V2 a cap on the pole strengths makes the bound hold with the poles for every output.

## Figures

**One pair of stencils removes the coarse-grid dispersion in media of index 1 to 3.5.**

![Figure 2](docs/figures/fig2_general.png)

**One trained network corrects the 60 nm grid on structures and materials outside its training.**

![Figure 3](docs/figures/fig3_general.png)

**The gradient is exact, needs no stored field history and costs far less than on the fine grid.**

![Figure 4](docs/figures/fig4_cost.png)

**Lenses designed on the learned grid perform as predicted, and lenses designed on the classical model do not.**

![Figure 5](docs/figures/fig5_volumetric.png)

## Field videos

Fields above the exit plane are each solver's exit field propagated by the angular spectrum onto a common 10 nm display grid, so every panel has the same resolution and differs only in the solver. Click a title for the MP4.

**[Held-out SiN stack 240, 420 nm](docs/videos/stack_fields_420nm.mp4)**: reference (Richardson 10/20 nm), learned 60 nm and classical 60 nm (top) and their differences from the reference on a 0.3× colour range (bottom). Relative error above the exit plane: 8% learned, 45% classical. This stack has the largest classical–learned gap of the 48 held-out stacks.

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
| [`code/field_figs/`](code/field_figs) | field snapshots and the videos in [`docs/videos/`](docs/videos) |
| [`code/_closure_sin/`](code/_closure_sin) | trained SiN correction network (`closure.pt`) and its training arguments |
| [`code/general/models/L0/`](code/general/models/L0) | correction network trained on the 168 random dielectric structures (`last.pt`, 4000 iterations) and its training arguments |
| [`code/general/models/V2/`](code/general/models/V2) | general network V2 for dielectrics with and without dispersion, trained on 2,000 random structures (`last.pt`, 6000 iterations), with the pole fits of the media, the stencils and its training arguments |
| [`paper/figdata/`](paper/figdata) | the records the figures of arXiv v1 are drawn from |
| [`docs/figures/`](docs/figures) | rendered figures of the paper |

Key modules in `code/`:

| module | role |
|---|---|
| `splg/` | importable classical, learned dielectric (V2 and L0) and SiN material constructors |
| `engine.py` | TorchFDTD adapter and explicit reference selector for paper scripts |
| `cuda_yee.py` | frozen reference CUDA kernels (NVRTC via CuPy): leapfrog update with octant tensors, *K*<sub>0</sub>/*N*<sub>0</sub> stencils, Lorentz poles, CPML, discrete adjoint |
| `train_sin.py` | the correction network (`ClosureSiN`), the classical coarse model and training through the solver |
| `sin.py` | SiN/SiO<sub>2</sub> layout, discrete Lorentz-pole fit of the Luke et al. Sellmeier, random stacks |
| `d4_yee.py`, `dist_yee.py` | D4 quarter solver with mirror ghosts; strip decomposition over several GPUs |
| `gen_data_sin.py` | 20 nm and 10 nm reference data |
| `design_lens_d4.py`, `design_lens_d4_dist.py` | lens inverse design on the learned grid, one GPU or several |
| `verify_lens_d4.py`, `lens_metrics.py` | fine-grid verification and lens metrics |
| `lens_eval.py` | isolated-aperture Rayleigh-Sommerfeld focus |
| `figstyle.py`, `fig*.py` | figure style and the figures of arXiv v1 |

Modules in `code/general/` use the same engine selector.

| module | role |
|---|---|
| `solver.py` | solver for any lossless dielectric volume: arbitrary source profiles, Bloch-periodic or absorbing lateral faces, discrete adjoint, classical 60 nm model |
| `pole_solver.py` | the same solver with Lorentz poles of one strength per pole and edge, for volumes with several dispersive media (periodic faces) |
| `validate_v2.py` | regenerates four held-out structures of the general network V2 against their stored orders |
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

For the paper scripts use Python 3.10 or later, a CUDA-enabled PyTorch,
CuPy 13, NumPy, SciPy and Matplotlib. The package needs
[TorchFDTD](https://github.com/hyoseokp/TorchFDTD) 1.8 or 1.9 (tested with 1.8.0, 1.8.2 and 1.9.0). The package
alone installs from PyPI with `python -m pip install splg-fdtd`. From the SPLG
checkout:

```bash
python -m pip install "torchfdtd[cuda-kernels]" -e ".[cuda,test]" matplotlib
python examples/metric.py --general
python examples/metric.py --general-l0
python examples/metric.py --sin
```

For the historical CUDA implementation, set `SPLG_ENGINE=reference`
before importing a study. The default is `torchfdtd`. With TorchFDTD
1.8 the quarter-lens and strip scripts (`test_d4.py`, `test_dist.py`,
`d4_yee.py`, `dist_yee.py`) run only with `SPLG_ENGINE=reference`
([engine versions](docs/VALIDATION.md#engine-versions)). See
[the migration guide](docs/MIGRATION.md) for the CPU example and the
scope of each option.

```bash
cd code
export LH_LAMBDAS_NM=$(cat lambdas50.txt)   # the 50 data wavelengths, 410 to 690 nm
python test_d4.py                            # quarter solver against the full cell (agreement about 1e-15 in float64)
python test_prep_sin.py                      # kernels against torch references
```

On Windows with a non-ASCII user name, NVRTC fails to decode its log from the default temp folder; set `TEMP`, `TMP` and `CUPY_CACHE_DIR` to an ASCII path first.

### Pipeline

```bash
# 1. reference data (20 and 10 nm, 50 wavelengths)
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
# 2. evaluate the released L0 model or train a new run
python evaluate.py models/L0 DATA CASES eval.json
python train.py DATA RUN --iters 4000        # optional, choose a new output directory
# 3. train PEDS on the same data and compare on the same test structures
python run_peds.py DATA peds
python held_orders.py DATA orders.npz learned=models/L0 peds=peds/corrected_0
```

`held_orders.py` takes a folder as a PEDS run if its path contains `peds` in lower case.

The reference data and the design runs are not in this repository, except the few records the figures need (`runs_pod/`, `tmp/`). They are in the [Zenodo archive](https://doi.org/10.5281/zenodo.25126994).

## Reproducing the figures

The figures shown above are drawn by these scripts. Inputs under `runs/` and `runs_local/` are not in this repository; they are part of the figure source data in the [Zenodo archive](https://doi.org/10.5281/zenodo.25126994).

```bash
cd code
for f in fig1_concept_master fig2_general fig3_general fig4_cost fig5_volumetric; do python $f.py; done
```

The figures of the first arXiv version, which covers the SiN stacks and lenses, are drawn by `fig2_dispersion.py`, `fig3_accuracy.py`, `fig5_design.py`, `fig6_focus.py`, `fig7_layers.py` and `fig8_scaling.py`.

Figures are written to `paper/manuscript/figures` from the records in [`paper/figdata`](paper/figdata), [`runs_pod`](runs_pod) and [`tmp`](tmp), each with a provenance record (`*_provenance.json`) holding the SHA-256 of the generator, the style module and every input.

## Related

- [TorchFDTD](https://github.com/hyoseokp/TorchFDTD): GPU FDTD with tiled adjoints by time-reversed reconstruction, used for the fine-grid references and benchmarks. H. Park and Y. Park, Inverse design of large-scale freeform meta-optics by breaking the memory wall of full-wave simulation, [arXiv:2609.30039](https://arxiv.org/abs/2609.30039) (2026).

## License

MIT, see [LICENSE](LICENSE).
