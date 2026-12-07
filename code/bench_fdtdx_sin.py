"""FDTDX (JAX) on the SiN problem of bench_sin.py: a uniform SiN layer of height H in silica (600 nm cladding, air above),
periodic width L, PML 480 nm along z, 20 nm cells, broadband x-polarized plane wave from the substrate, exit-plane phasors
at 51 wavelengths, T fs. SiN is the two-pole Lorentz form of the Luke 2015 Sellmeier (--one-pole: its ultraviolet term only;
--nondispersive: eps at 540 nm). Forward runs only.
usage: python bench_fdtdx_sin.py L_UM H_NM T_FS [--one-pole | --nondispersive]"""
import json
import math
import sys
import time

import jax
import jax.numpy as jnp

import fdtdx

L, H, T = float(sys.argv[1]) * 1e-6, float(sys.argv[2]) * 1e-9, float(sys.argv[3]) * 1e-15
disp = "--nondispersive" not in sys.argv
dx, c0 = 20e-9, 299792458.0
pml = 24
lam = [v * 1e-9 for v in range(420, 671, 5)]
LUKE = ((3.0249, 0.1353406 ** 2), (40314.0, 1239.842 ** 2))
terms = LUKE[:1] if "--one-pole" in sys.argv else LUKE
if disp:
    poles = tuple(fdtdx.LorentzPole(resonance_frequency=2 * math.pi * c0 / (math.sqrt(C) * 1e-6), damping=0.0, delta_epsilon=B) for B, C in terms)
    sin_m = fdtdx.Material(permittivity=1.0, dispersion=fdtdx.DispersionModel(poles=poles))
else:
    sin_m = fdtdx.Material(permittivity=1 + sum(B * 0.54 ** 2 / (0.54 ** 2 - C) for B, C in LUKE))
sio2, air = fdtdx.Material(permittivity=1.444 ** 2), fdtdx.Material(permittivity=1.0)
nH = int(round(H / dx))
ncl, nbelow, nabove = 30, 30, 30                                          # cladding 600 nm, 600 nm below, 600 nm above
nz = pml + nbelow + nH + ncl + nabove + pml
nl = int(round(L / dx))
config = fdtdx.SimulationConfig(time=T, grid=fdtdx.UniformGrid(spacing=dx), backend="gpu", dtype=jnp.float32, courant_factor=0.99, gradient_config=None)
volume = fdtdx.SimulationVolume(partial_grid_shape=(nl, nl, nz), material=air)
bc = fdtdx.BoundaryConfig(boundary_type_minx="periodic", boundary_type_maxx="periodic", boundary_type_miny="periodic",
                          boundary_type_maxy="periodic", thickness_grid_minz=pml, thickness_grid_maxz=pml)
bounds, constraints = fdtdx.boundary_objects_from_config(bc, volume)
objects = [volume, *bounds.values()]
z_sub = pml + nbelow


def slab(nc, mat, margin):
    o = fdtdx.UniformMaterialObject(partial_grid_shape=(None, None, nc), material=mat)
    constraints.extend([o.same_size(volume, axes=(0, 1)), o.place_relative_to(volume, axes=(0, 1, 2), own_positions=(0, 0, -1), other_positions=(0, 0, -1),
                                                                              grid_margins=(0, 0, margin))])
    return o


sub, stack, clad = slab(z_sub, sio2, 0), slab(nH, sin_m, z_sub), slab(ncl, sio2, z_sub + nH)
f0, f1 = c0 / 670e-9, c0 / 420e-9
src = fdtdx.UniformPlaneSource(partial_grid_shape=(None, None, 1), direction="+", fixed_E_polarization_vector=(1, 0, 0),
                               wave_character=fdtdx.WaveCharacter(wavelength=540e-9),
                               temporal_profile=fdtdx.GaussianPulseProfile(spectral_width=fdtdx.WaveCharacter(frequency=f1 - f0),
                                                                           center_wave=fdtdx.WaveCharacter(frequency=(f0 + f1) / 2)))
constraints += [src.same_size(volume, axes=(0, 1)), src.place_relative_to(volume, axes=(0, 1, 2), own_positions=(0, 0, -1), other_positions=(0, 0, -1),
                                                                          grid_margins=(0, 0, pml + 6))]
det = fdtdx.PhasorDetector(partial_grid_shape=(None, None, 1), wave_characters=[fdtdx.WaveCharacter(wavelength=l) for l in lam], components=("Ex", "Ey"), plot=False)
constraints += [det.same_size(volume, axes=(0, 1)), det.place_relative_to(volume, axes=(0, 1, 2), own_positions=(0, 0, -1), other_positions=(0, 0, -1),
                                                                          grid_margins=(0, 0, z_sub + nH + ncl + 24))]
objects += [sub, stack, clad, src, det]
key = jax.random.PRNGKey(0)
objs, arrays, params, config, _ = fdtdx.place_objects(object_list=objects, config=config, constraints=constraints, key=key)
steps = int(round(config.time / config.time_step_duration))


def forward(params, arrays):
    arrays, new_objs, _ = fdtdx.apply_params(arrays, objs, params, key)
    _, arrays = fdtdx.run_fdtd(arrays=arrays, objects=new_objs, config=config, key=key, show_progress=False)
    ph = arrays.detector_states[det.name]["phasor"]
    return jnp.sum(jnp.abs(ph) ** 2), ph


fn = jax.jit(forward)
times = []
for rep in range(2):
    t0 = time.time()
    out = fn(params, arrays)
    jax.block_until_ready(out)
    times.append(time.time() - t0)
    print(f"call {rep}: {times[-1]:.2f} s", flush=True)
cells = nl * nl * nz
res = dict(code="fdtdx " + getattr(fdtdx, "__version__", ""), L_um=L * 1e6, H_nm=H * 1e9, dispersive=disp, poles=len(terms) if disp else 0, grid=[nl, nl, nz],
           cells=cells, steps=steps, first_call_s=times[0], best_s=min(times[1:]), ns_per_cell_step=min(times[1:]) / (cells * steps) * 1e9,
           finite=bool(jnp.isfinite(out[0])), value=float(out[0]), peak_gib=jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 2 ** 30)
print(json.dumps(res), flush=True)
json.dump(res, open(f"bench_fdtdx_sin_L{L * 1e6:g}_H{int(round(H * 1e9))}_p{res['poles']}.json", "w"), indent=1)
