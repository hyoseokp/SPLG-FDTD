"""Fig. 2 data: largest relative phase-velocity error over all directions vs points per wavelength,
for Yee and for the fitted K0/N0 Hodges (dt = 0.42 cells), in air, silica and silicon nitride."""
import json

import numpy as np

from disp_theory import ball, omegas

FIT = json.load(open("k0n0_fit.json"))["0.42"]
out = {}
for name, n in (("air", 1.0), ("SiO2", 1.444), ("SiN", 2.0)):
    rows = []
    for ppw in np.geomspace(2.6, 40, 40):
        k = ball(2 * np.pi / ppw, 6, 16, 16)
        kk = k[np.isclose(np.linalg.norm(k, axis=1), 2 * np.pi / ppw)]      # shell at this wavenumber
        kn = np.linalg.norm(kk, axis=1)
        w_y, *_ = omegas(kk, np.zeros(6), np.zeros(6), 0.42 / n)
        w_l, *_ = omegas(kk, np.array(FIT["k0"]), np.array(FIT["n0"]), 0.42 / n)
        rows.append(dict(ppw=float(ppw), yee=float(np.abs(w_y / kn[:, None] - 1).max()),
                         learned=float(np.abs(w_l / kn[:, None] - 1).max())))
    out[name] = rows
json.dump(out, open("../paper/figdata/dispersion.json", "w"), indent=1)
for name in out:
    r = {round(x["ppw"], 1): (x["yee"], x["learned"]) for x in out[name]}
    sel = [x for x in out[name] if abs(x["ppw"] - 3.5) < 0.15 or abs(x["ppw"] - 7.0) < 0.3 or abs(x["ppw"] - 10.5) < 0.4]
    print(name, [(round(x["ppw"], 1), f"{x['yee']:.1e}", f"{x['learned']:.1e}") for x in sel])
