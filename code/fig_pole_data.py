"""Data of Fig. 2d: refractive index of TiO2 (Siefke Sellmeier) and of the explicit two-pole Lorentz model of the
60 nm and 20 nm grids at their time steps (tio2.fit_poles), on the 400-700 nm band. CPU only.
usage: python fig_pole_data.py  ->  ../paper/figdata/tio2_pole_fit.json"""
import json

import numpy as np

import tio2

lam = np.linspace(400, 700, 301)
out = dict(lambdas=lam.tolist(), sellmeier=tio2.n_sellmeier(lam).tolist(), grids={})
for dx, dt in ((60, 0.42), (20, 0.99 / np.sqrt(3))):
    ei, coef, err = tio2.fit_poles(dx, dt)
    n = np.sqrt(tio2.eps_discrete(lam, dx, dt, ei, coef))
    out["grids"][str(dx)] = dict(dt=dt, eps_inf=ei, poles=coef, max_dn=err, n=n.tolist(),
                                 max_dn_band=float(np.abs(n - tio2.n_sellmeier(lam)).max()))
    print(dx, "eps_inf", round(ei, 3), "max |dn|", err)
json.dump(out, open("../paper/figdata/tio2_pole_fit.json", "w"), indent=1)
