"""Exercise the original training entry points in isolated study layouts."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch


def training_case(name, target):
    # One process per geometry because the paper installs its domain in common.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
    from engine import ENGINE
    import common as cm

    cm.T_PHYS_S = 28e-15
    torch.manual_seed(29)
    if name == "quadrants":
        import train_closure as tc

        co = tc.Coarse("cuda")
        n = co.grid.n * 6
        coeff = tc.hb.full_subpixel(torch.rand(1, n, n, device="cuda"), 6)
        args = (coeff,)
    elif name == "octants":
        import train3d as td

        co = td.Coarse3D("cuda")
        n = co.grid.n * 6
        args = (td.classical(torch.rand(1, 72, n, n, device="cuda"), co.P),)
    else:
        import train_tio2 as tt

        co = tt.Coarse("cuda")
        n = co.grid.n * 3
        t, w = co.classical(torch.rand(1, tt.a.H // 20, n, n, device="cuda"))
        args = (t, *w)
    assert type(co.cy).__module__ == ("cuda_yee" if ENGINE == "reference" else "torchfdtd.hodge.cuda")
    args = tuple(v.detach().requires_grad_() for v in args)
    orders = co.orders(args[0], args[1:]) if len(args) > 1 else co.orders(args[0])
    grads = torch.autograd.grad(orders.abs().square().sum(), args)
    np.savez(target, *(v.detach().cpu().numpy() for v in (co.e_ref, orders, *grads)))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA and CuPy required")
@pytest.mark.parametrize("name", ["quadrants", "octants", "tio2"])
def test_orders_and_transpose(name, tmp_path):
    results = []
    for engine in ("reference", "torchfdtd"):
        output = tmp_path / (engine + ".npz")
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), name, str(output)],
            env=dict(
                os.environ,
                SPLG_ENGINE=engine,
                LH_PERIOD_NM="1560",
                LH_LAMBDAS_NM="480,540,630",
                LH_TIO2_T_FS="28",
                LH_CUDA_GRAPH="0",
            ),
            check=True,
        )
        with np.load(output) as archive:
            results.append([archive[key] for key in archive.files])
    assert len(results[0]) == len(results[1])
    errors = []
    for ref, actual in zip(*results):
        norm = np.linalg.norm(ref)
        assert norm > 0
        errors.append(np.linalg.norm(actual - ref) / norm)
    print(name, "reference sheet, orders and material VJPs", errors)
    assert np.all(np.array(errors) < 2e-5)


if __name__ == "__main__":
    training_case(*sys.argv[1:])
