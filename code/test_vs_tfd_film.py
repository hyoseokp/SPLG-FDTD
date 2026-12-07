"""Validation 2: the same uniform film with TorchFDTD and with yee3d_torch on the 20 nm grid."""
import numpy as np
import torch

import common as cm
import tfd_ref
import yee3d_torch as yt
from test_thinfilm import airy_t, run as run_mine

if __name__ == "__main__":
    ref = tfd_ref.build(20, n_lat=8, nq=2)
    film = tfd_ref.run(ref, tfd_ref.eps_array(ref["spec"], 8, eps_layer=cm.EPS_SIN))[0][:, :, 0].mean(1)
    sub = tfd_ref.run(ref, tfd_ref.eps_array(ref["spec"], 8, eps_layer=cm.EPS_SIO2, eps_air=cm.EPS_SIO2))[0][:, :, 0].mean(1)
    t_tfd = film / sub
    t_mine, _ = run_mine(20, 0.99 / np.sqrt(3))
    ta = airy_t(np.array(cm.LAMBDAS_NM))
    print("TorchFDTD vs analytic, phase deg:", np.round(np.degrees(np.angle(t_tfd / ta)), 2))
    print("mine      vs analytic, phase deg:", np.round(np.degrees(np.angle(t_mine / ta)), 2))
    print("mine vs TorchFDTD |rel diff|    :", np.round(np.abs(t_mine / t_tfd - 1), 5))
