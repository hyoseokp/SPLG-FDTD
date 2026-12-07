"""Fig. 2 data: uniform SiN film transmission errors against the Airy formula for TorchFDTD 20/10 nm and their
Richardson combination, our 20 nm and 60 nm Yee, and the 60 nm grid with the fitted K0/N0 Hodges."""
import json

import numpy as np

import common as cm
from test_film_k0n0 import film_t
from test_richardson_film import film as tfd_film
from test_thinfilm import airy_t

if __name__ == "__main__":
    lam = np.array(cm.LAMBDAS_NM)
    ta = airy_t(lam)
    fit = json.load(open("k0n0_fit.json"))["0.42"]
    t20, t10 = tfd_film(20), tfd_film(10)
    rows = {"TorchFDTD 20 nm": t20, "TorchFDTD 10 nm": t10, "Richardson 20/10 nm": (4 * t10 - t20) / 3,
            "Yee 60 nm": film_t(60, 0.42), "K0N0 60 nm": film_t(60, 0.42, fit["k0"], fit["n0"])}
    out = {k: dict(phase_err_deg=np.degrees(np.angle(v / ta)).round(3).tolist(),
                   rel_err=np.abs(v / ta - 1).round(5).tolist()) for k, v in rows.items()}
    json.dump(dict(lambdas=lam.tolist(), airy_abs=np.abs(ta).round(5).tolist(), **out),
              open("../paper/figdata/film.json", "w"), indent=1)
    for k, v in out.items():
        print(f"{k:>22}: max phase err {np.abs(v['phase_err_deg']).max():.2f} deg, max rel err {max(v['rel_err']):.4f}")
