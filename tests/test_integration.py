"""Executable comparisons with the original solvers. No training data needed."""

import json
from pathlib import Path
import sys

import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "general"))
from splg import Closure
from splg.api import M, SIN
from torchfdtd.hodge import HodgeSimulation, GENERAL, classical
import solver as sv
import reference_solver as reference

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA and CuPy required")


def relative(x, y):
    return ((x.detach() - y.detach()).norm() / y.detach().norm().clamp_min(1e-30)).item()


def test_without_pretrained_weights():
    with pytest.raises(FileNotFoundError, match="last.pt"):
        Closure.from_pretrained("general")
    eps = torch.full((1, 36, 12, 12), 2.0, dtype=torch.float64, requires_grad=True)
    m = Closure()(eps)
    assert m.fit == GENERAL
    grid = m.grid(17, (0.55, 0.66), source_z=3, monitor_z=8, pml=2)
    sim = HodgeSimulation(grid, torch.linspace(-1, 1, 17, dtype=eps.dtype), chunk=4)
    (grad,) = torch.autograd.grad(sim.run(metric=m.metric).abs().square().sum(), eps)
    assert grad.isfinite().all() and grad.norm() > 0
    fit = json.loads((CODE / "k0n0_coarse_sin.json").read_text())["60"]
    assert (SIN.k0, SIN.n0, M) == tuple(tuple(fit[k]) for k in ("k0", "n0", "m"))


@pytest.mark.cuda
@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_profiled_solver(dtype):
    sv.install(360, 16, 600, [550, 600, 700])
    fit = json.loads((CODE / "general/k0n0_60_0.42.json").read_text())
    gen = torch.Generator(device="cuda").manual_seed(44)
    eps = 1 + torch.rand(1, 126, 30, 30, device="cuda", dtype=dtype, generator=gen) * 3
    old = reference.classical(eps, 43)
    new = classical(eps)
    assert relative(new, old) < (1e-6 if dtype == torch.float32 else 2e-13)

    def run(module):
        sim = module.Solver(60, sponge_nm=120, dtype=dtype, stencils=fit)
        sim.set_bloch([[0.2, 0.3]])
        t = old.detach().requires_grad_()
        y = sim.run(t, sim.bloch_phase())
        (grad,) = torch.autograd.grad(y.abs().square().sum(), t)
        return y, grad

    a, b = run(reference), run(sv)
    errors = [relative(x, y) for x, y in zip(b, a)]
    print(dtype, "Bloch field and dT", errors)
    assert max(errors) < (5e-6 if dtype == torch.float32 else 5e-13)


@pytest.mark.cuda
@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sin_checkpoint(dtype):
    import common as cm
    import cuda_yee
    import sin
    import yee3d_torch as yt
    from splg.sin_model import apply_closure

    # Independent field reference with identical drive (profiled runs can set yt.source_waveform).
    sin.install(360, 20.0, 600)
    cm.PERIOD_NM = 600
    cm.LAMBDAS_NM = (450.0, 540.0, 660.0)
    net = Closure.from_pretrained("sin").to("cuda", dtype)
    gen = torch.Generator(device="cuda").manual_seed(72)
    rho = torch.rand(1, 18, 30, 30, device="cuda", dtype=dtype, generator=gen, requires_grad=True)
    material = net(rho)
    ref = yt.Simulation(yt.Grid(60, 0.42), "cuda", dtype)
    ref.wave = torch.randn(ref.g.steps, generator=gen, device="cuda", dtype=dtype)
    cy = cuda_yee.CudaYee(ref, SIN.k0, SIN.n0)
    ei, coef, _ = sin.fit_poles(60, 0.42)
    cy.set_poles(coef, M)
    t, w = sin.coarse_classical_fast(rho, ei, ref.g.nz + 1)
    t, w = apply_closure(net.net, rho, t, w, ei, diagonal=yt.oct_diagonals)
    for x, y in zip([material.metric.octants, *material.poles.weights], [t, *w]):
        torch.testing.assert_close(x, y)
    b = cuda_yee.run(cy, t, W=w)
    grid = material.grid(ref.g.steps, (0.45, 0.54, 0.66))
    sim = HodgeSimulation(grid, ref.wave, engine="cuda")
    with pytest.warns(RuntimeWarning, match="Lanczos"):
        c = sim.run(metric=material.metric, poles=material.poles)
    db, dc = [torch.autograd.grad(z.abs().square().sum(), rho)[0] for z in (b, c)]
    errors = relative(c, b), relative(dc, db)
    print(dtype, "SiN field and density VJP", errors)
    assert max(errors) < (2e-5 if dtype == torch.float32 else 2e-12)
