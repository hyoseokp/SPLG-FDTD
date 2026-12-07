"""Validation 5: Richardson extrapolation of TorchFDTD 20 nm and 10 nm on the uniform film vs Airy."""
import numpy as np

import common as cm
import tfd_ref
from test_thinfilm import airy_t


def film(dx):
    ref = tfd_ref.build(dx, n_lat=8, nq=2)
    sp = ref["spec"]
    e = tfd_ref.run(ref, tfd_ref.eps_array(sp, 8, eps_layer=cm.EPS_SIN))[0][:, :, 0].mean(1)
    r = tfd_ref.run(ref, tfd_ref.eps_array(sp, 8, eps_layer=cm.EPS_SIO2, eps_air=cm.EPS_SIO2))[0][:, :, 0].mean(1)
    return e / r


if __name__ == "__main__":
    ta = airy_t(np.array(cm.LAMBDAS_NM))
    t20, t10 = film(20), film(10)
    tr = (4 * t10 - t20) / 3
    for name, t in (("TFD 20 nm", t20), ("TFD 10 nm", t10), ("Richardson", tr)):
        print(f"{name:>11}: phase err deg {np.round(np.degrees(np.angle(t / ta)), 2)}  |t/t_a-1| max {np.abs(t / ta - 1).max():.4f}")
