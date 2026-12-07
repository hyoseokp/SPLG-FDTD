"""GPU reference cost: FDTDX (JAX) on the same volumetric problem as bench3d and bench_meep: TiO2 layer of height H on
silica, air above, periodic laterally (width L), PML 480 nm along z, 20 nm cells, broadband x-polarized plane wave from
the substrate, exit-plane phasors at 9 wavelengths, 60 fs of physical time. TiO2 is the two-pole Lorentz form of the
Siefke Sellmeier (--nondispersive: eps at 540 nm). Forward: uniform layer. Gradient (--grad): the layer is a 20 nm voxel
Device and FDTDX's adjoint gives d(exit power)/d(voxels): time-reversible with an uncompressed interface record when
non-dispersive, checkpointed (--ckpt K checkpoints, default 20) when dispersive (FDTDX 0.6.3 has no reversible
gradient for dispersive media).
usage: python bench_fdtdx.py L_UM H_NM [--nondispersive] [--grad] [--ckpt K]"""
import json
import math
import sys
import time

import jax
import jax.numpy as jnp

import fdtdx

L, H = float(sys.argv[1]) * 1e-6, float(sys.argv[2]) * 1e-9
disp = "--nondispersive" not in sys.argv
grad = "--grad" in sys.argv
nckpt = int(sys.argv[sys.argv.index("--ckpt") + 1]) if "--ckpt" in sys.argv else 20
device = grad or "--device" in sys.argv                                 # voxel Device layer (always for gradients)
gamma = float(sys.argv[sys.argv.index("--gamma") + 1]) if "--gamma" in sys.argv else 0.0   # pole damping (rad/s)
dx, c0 = 20e-9, 299792458.0
pml = 24
lam = [420e-9, 450e-9, 470e-9, 510e-9, 540e-9, 570e-9, 600e-9, 635e-9, 670e-9]
SIEFKE = ((0.6377579417631474, 0.09932777016261009), (3.5250338280915408, 0.034835477625238975))   # B, C [um^2]
if disp:   # B lam^2 / (lam^2 - C) = B w0^2 / (w0^2 - w^2), w0 = 2 pi c / sqrt(C)
    poles = tuple(fdtdx.LorentzPole(resonance_frequency=2 * math.pi * c0 / (math.sqrt(C) * 1e-6), damping=gamma, delta_epsilon=B)
                  for B, C in SIEFKE)
    tio2 = fdtdx.Material(permittivity=1.0, dispersion=fdtdx.DispersionModel(poles=poles))
else:
    tio2 = fdtdx.Material(permittivity=1 + sum(B * 0.54 ** 2 / (0.54 ** 2 - C) for B, C in SIEFKE))
sio2, air = fdtdx.Material(permittivity=1.444 ** 2), fdtdx.Material(permittivity=1.0)
if disp and device:   # the air of a dispersive Device carries the same poles with zero strength (pole-free air gives NaN)
    air = fdtdx.Material(permittivity=1.0, dispersion=fdtdx.DispersionModel(poles=tuple(
        fdtdx.LorentzPole(resonance_frequency=p.resonance_frequency, damping=gamma, delta_epsilon=0.0) for p in poles)))
nz = 2 * pml + int(round((0.12e-6 + 0.48e-6 + H + 0.48e-6 + 0.12e-6) / dx))
nl = int(round(L / dx))
config = fdtdx.SimulationConfig(time=60e-15, grid=fdtdx.UniformGrid(spacing=dx), backend="gpu", dtype=jnp.float32,
                                courant_factor=0.99,
                                gradient_config=None if not grad else
                                fdtdx.GradientConfig(method="checkpointed", num_checkpoints=nckpt) if disp else
                                fdtdx.GradientConfig(method="reversible", recorder=fdtdx.Recorder(modules=[])))
volume = fdtdx.SimulationVolume(partial_grid_shape=(nl, nl, nz), material=air)
bc = fdtdx.BoundaryConfig(boundary_type_minx="periodic", boundary_type_maxx="periodic", boundary_type_miny="periodic",
                          boundary_type_maxy="periodic", thickness_grid_minz=pml, thickness_grid_maxz=pml)
bounds, constraints = fdtdx.boundary_objects_from_config(bc, volume)
objects = [volume, *bounds.values()]
z_sub = pml + 6 + 24                                                    # slab bottom (grid index)
sub = fdtdx.UniformMaterialObject(partial_grid_shape=(None, None, z_sub), material=sio2)
constraints += [sub.same_size(volume, axes=(0, 1)), sub.place_relative_to(volume, axes=(0, 1, 2), own_positions=(0, 0, -1),
                                                                         other_positions=(0, 0, -1))]
nH = int(round(H / dx))
if device:
    layer = fdtdx.Device(materials={"air": air, "tio2": tio2}, param_transforms=[fdtdx.ClosestIndex()],   # binary voxels
                         partial_grid_shape=(None, None, nH), partial_voxel_grid_shape=(1, 1, 1))
else:
    layer = fdtdx.UniformMaterialObject(partial_grid_shape=(None, None, nH), material=tio2)
constraints += [layer.same_size(volume, axes=(0, 1)),
                layer.place_relative_to(volume, axes=(0, 1, 2), own_positions=(0, 0, -1), other_positions=(0, 0, -1),
                                        grid_margins=(0, 0, z_sub))]
f0, f1 = c0 / 670e-9, c0 / 420e-9
src = fdtdx.UniformPlaneSource(partial_grid_shape=(None, None, 1), direction="+", fixed_E_polarization_vector=(1, 0, 0),
                               wave_character=fdtdx.WaveCharacter(wavelength=540e-9),
                               temporal_profile=fdtdx.GaussianPulseProfile(
                                   spectral_width=fdtdx.WaveCharacter(frequency=f1 - f0),
                                   center_wave=fdtdx.WaveCharacter(frequency=(f0 + f1) / 2)))
constraints += [src.same_size(volume, axes=(0, 1)),
                src.place_relative_to(volume, axes=(0, 1, 2), own_positions=(0, 0, -1), other_positions=(0, 0, -1),
                                      grid_margins=(0, 0, pml + 6))]
det = fdtdx.PhasorDetector(partial_grid_shape=(None, None, 1), wave_characters=[fdtdx.WaveCharacter(wavelength=l) for l in lam],
                           components=("Ex", "Ey"), plot=False)
constraints += [det.same_size(volume, axes=(0, 1)),
                det.place_relative_to(volume, axes=(0, 1, 2), own_positions=(0, 0, -1), other_positions=(0, 0, -1),
                                      grid_margins=(0, 0, z_sub + nH + 24))]
objects += [sub, layer, src, det]
key = jax.random.PRNGKey(0)
t0 = time.time()
objs, arrays, params, config, _ = fdtdx.place_objects(object_list=objects, config=config, constraints=constraints, key=key)
t_place = time.time() - t0
steps = int(round(config.time / config.time_step_duration))


def forward(params, arrays):
    arrays, new_objs, _ = fdtdx.apply_params(arrays, objs, params, key)
    _, arrays = fdtdx.run_fdtd(arrays=arrays, objects=new_objs, config=config, key=key, show_progress=False)
    ph = arrays.detector_states[det.name]["phasor"]
    return jnp.sum(jnp.abs(ph) ** 2), ph


# no outer jit with a Device: with a dispersive Device FDTDX rebuilds its source filter on the host in apply_params
fn = jax.value_and_grad(forward, has_aux=True) if grad else forward if device else jax.jit(forward)
times = []
for rep in range(3):
    t0 = time.time()
    out = fn(params, arrays)
    jax.block_until_ready(out)
    times.append(time.time() - t0)
    print(f"call {rep}: {times[-1]:.2f} s", flush=True)
val = out[0][0] if grad else out[0]
cells = nl * nl * nz
res = dict(code="fdtdx " + fdtdx.__version__ if hasattr(fdtdx, "__version__") else "fdtdx", L_um=L * 1e6, H_nm=H * 1e9,
           dispersive=disp, grad=grad, grad_method=None if not grad else f"checkpointed {nckpt}" if disp else "reversible", grid=[nl, nl, nz], cells=cells, steps=steps, dt_s=config.time_step_duration,
           place_s=t_place, first_call_s=times[0], best_s=min(times[1:]),
           ns_per_cell_step=min(times[1:]) / (cells * steps) * 1e9, finite=bool(jnp.isfinite(val)), value=float(val),
           peak_gib=jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 2 ** 30)
print(json.dumps(res), flush=True)
with open(f"bench_fdtdx_L{L * 1e6:g}_H{int(round(H * 1e9))}{'_disp' if disp else ''}{'_grad' if grad else ''}.json", "w") as f:
    json.dump(res, f, indent=1)
