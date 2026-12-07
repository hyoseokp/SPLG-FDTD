"""CPU reference cost: MEEP (MPI) on the same volumetric problem as bench3d: a TiO2 slab of height H on silica, air
above, periodic laterally (width L), PML 480 nm along z, 20 nm resolution, broadband x-polarized plane wave from the
substrate, exit-plane DFT at 9 wavelengths, 60 fs of physical time. TiO2 non-dispersive (eps at 540 nm) or the
two-pole Lorentz fit of the Siefke Sellmeier (--dispersive). Run with mpirun -np N.
usage: mpirun -np 128 python bench_meep.py L_UM H_NM [--dispersive]"""
import json
import sys
import time

import meep as mp
import numpy as np

L, H = float(sys.argv[1]), float(sys.argv[2]) * 1e-3
disp = "--dispersive" in sys.argv
res = 50                                        # 20 nm (units of 1 um)
pml, gap_src, gap_mon = 0.48, 0.48, 0.48
Lz = 2 * pml + gap_src + 0.12 + H + gap_mon + 0.12
z0 = -Lz / 2
zs, zH = z0 + pml + 0.12, z0 + pml + 0.12 + gap_src            # source plane, slab bottom
lam = np.array([420, 450, 470, 510, 540, 570, 600, 635, 670]) * 1e-3
T_units = 60e-15 * 299792458.0 / 1e-6                            # 60 fs in units of a / c

if disp:                                        # Siefke Sellmeier: n^2 = 1 + sum B L^2 / (L^2 - C)
    sus = [mp.LorentzianSusceptibility(frequency=1 / np.sqrt(C), gamma=0, sigma=B)
           for B, C in ((0.6377579417631474, 0.09932777016261009), (3.5250338280915408, 0.034835477625238975))]
    tio2 = mp.Medium(epsilon=1.0, E_susceptibilities=sus)
else:
    n540 = np.sqrt(1 + sum(B * 0.54 ** 2 / (0.54 ** 2 - C) for B, C in ((0.6377579417631474, 0.09932777016261009),
                                                                     (3.5250338280915408, 0.034835477625238975))))
    tio2 = mp.Medium(epsilon=n540 ** 2)
geometry = [mp.Block(center=mp.Vector3(0, 0, (z0 + zH) / 2), size=mp.Vector3(mp.inf, mp.inf, zH - z0), material=mp.Medium(epsilon=1.444 ** 2)),
            mp.Block(center=mp.Vector3(0, 0, zH + H / 2), size=mp.Vector3(mp.inf, mp.inf, H), material=tio2)]
fcen, df = 1 / 0.54, 1 / 0.40 - 1 / 0.70
src = [mp.Source(mp.GaussianSource(fcen, fwidth=df), component=mp.Ex, center=mp.Vector3(0, 0, zs), size=mp.Vector3(L, L, 0))]
sim = mp.Simulation(cell_size=mp.Vector3(L, L, Lz), resolution=res, geometry=geometry, sources=src,
                    boundary_layers=[mp.PML(pml, direction=mp.Z)], k_point=mp.Vector3(), Courant=0.5)
mon = sim.add_dft_fields([mp.Ex, mp.Ey], 1 / lam, where=mp.Volume(center=mp.Vector3(0, 0, zH + H + gap_mon), size=mp.Vector3(L, L, 0)))
t0 = time.time()
sim.init_sim()
t_init = time.time() - t0
t0 = time.time()
sim.run(until=T_units)
t_run = time.time() - t0
if mp.am_master():
    cells = (L * res) ** 2 * Lz * res
    steps = T_units / (0.5 / res)
    out = dict(L_um=L, H_nm=H * 1e3, dispersive=disp, processes=mp.count_processors(), init_s=t_init, run_s=t_run,
               cells=cells, steps=steps, ns_per_cell_step=t_run / (cells * steps) * 1e9)
    print(json.dumps(out), flush=True)
    with open(f"bench_meep_L{L}_H{int(H * 1e3)}{'_disp' if disp else ''}_np{mp.count_processors()}.json", "w") as f:
        json.dump(out, f, indent=1)
