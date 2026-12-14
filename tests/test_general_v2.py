"""The general model with dispersion (V2): checkpoint, bounds of every material, per-pole solver, held-out orders."""

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "general"))
import solver as sv
from splg import Closure
from splg.api import GENERAL_V2
from splg.cholesky import _mat
from splg.poles import Strengths
from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import GENERAL, Lorentz

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA and CuPy required")
# The engine has no proof for coupled poles and screens them by a Ritz estimate. The pole cap is the proof.
screened = pytest.mark.filterwarnings("ignore:Coupled Lorentz CFL screened:RuntimeWarning")
DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, gpu])]
Z0 = 54  # voxels of silica below and of air above the device in the study layout


@pytest.fixture(autouse=True)
def restore_layout(monkeypatch):
    import common as cm

    for key in (
        "PERIOD_NM",
        "LAYER_NM",
        "T_PHYS_S",
        "LAMBDAS_NM",
        "Z_LO_NM",
        "Z_HI_NM",
        "SRC_Z_NM",
        "MON_Z_NM",
        "grid_spec",
    ):
        monkeypatch.setattr(cm, key, getattr(cm, key))


def relative(x, y):
    return ((x.detach() - y.detach()).norm() / y.detach().norm().clamp_min(1e-30)).item()


def device_volume(net, rho, a, b, below=Z0, above=Z0):
    """Silica, the fraction rho of medium b in medium a, air: eps_inf, pole strengths and the slab."""
    B, Z, n, _ = rho.shape
    e, p = net.mix(rho, a, b)
    eps = torch.cat([e.new_full((B, below, n, n), 1.444**2), e, e.new_ones(B, above, n, n)], 1)
    s = torch.cat([p.new_zeros(B, p.shape[1], below, n, n), p, p.new_zeros(B, p.shape[1], above, n, n)], 2)
    return eps, s, (below, below + Z)


def blocks(seed, shape=(1, 18, 24, 24), device="cpu", dtype=torch.float32):
    """Random fractions with sharp and graded interfaces."""
    gen = torch.Generator().manual_seed(seed)
    rho = torch.rand(shape, generator=gen, dtype=torch.float64)
    rho = torch.where(rho > 0.6, torch.ones_like(rho), torch.where(rho < 0.3, torch.zeros_like(rho), rho))
    return rho.to(device, dtype)


def test_bundled_checkpoint(tmp_path, monkeypatch):
    path = CODE / "general/models/V2/last.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "866a2f04b77be2d2259262bcc1b8f41d7b7c256757a326774634524af3c23fa2"
    )
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert set(data) == {"net", "it", "stencils", "fits", "args"} and data["it"] == 6000
    assert data["args"] == json.loads(path.with_name("args.json").read_text())
    assert (data["args"]["structures"], data["args"]["dt"]) == (2000, 0.35)
    fit = json.loads((CODE / "general/k0n0_60_0.35.json").read_text())
    assert all(data["stencils"][k] == fit[k] for k in ("dt", "k0", "n0"))
    assert (GENERAL_V2.k0, GENERAL_V2.n0, GENERAL_V2.courant) == (tuple(fit["k0"]), tuple(fit["n0"]), fit["dt"])
    monkeypatch.chdir(tmp_path)
    net = Closure.from_pretrained("general")
    assert net.kind == "general" and net.fit == GENERAL_V2 and len(net.w2) == 4
    assert not net.training and all(not v.requires_grad for v in net.parameters())
    torch.testing.assert_close(net.net.state_dict(), data["net"], rtol=0, atol=0)
    assert sorted(net.media) == ["Al2O3", "HfO2", "SiN", "SiO2", "TiO2"]
    assert net.medium(2.0) == (4.0, (0.0,) * 4) and net.medium("SiN")[0] == pytest.approx(1.910013)
    # The models of arXiv v1 keep explicit names, and a checkpoint loads under its own name only.
    legacy = Closure.from_pretrained("general-l0")
    assert legacy.kind == "general-l0" and legacy.fit == GENERAL
    with pytest.raises(ValueError, match="general-l0"):
        Closure.from_pretrained("general", CODE / "general/models/L0/last.pt")
    with pytest.raises(ValueError, match="calibration"):
        Closure.from_pretrained("general-l0", path)
    with pytest.raises(ValueError, match="general model"):
        legacy(torch.ones(1, 18, 24, 24), strengths=torch.zeros(1, 4, 18, 24, 24))


@screened
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("b", [2.4, "SiN"])
def test_material_bounds(device, b):
    """Positive octants below the vacuum cap, and pole strengths below the pole cap, on either device."""
    net = Closure.from_pretrained("general").to(device)
    rho = blocks(7, device=device).requires_grad_()
    eps, s, slab = device_volume(net, rho, 1.0, b, 12, 12)
    material = net(eps, s, slab=slab)
    t = material.metric.octants
    assert t.shape == (1, 15, 8, 6, 8, 8) and t.dtype == torch.float32 and t.device.type == device
    eig = torch.linalg.eigvalsh(_mat(t.detach().double().movedim(3, -1)))
    print(device, b, "octant eigenvalues", eig.min().item(), eig.max().item())
    assert eig.min() > 0 and eig.max() <= 1 + 1e-5
    assert material.fit == GENERAL_V2 and material.shape == (8, 8, 14)
    assert material.metric.index == pytest.approx(2.4, abs=1e-6) if b == 2.4 else 2.0 < material.metric.index < 2.1
    grid = material.grid(48, (0.55, 0.66), source_z=3, monitor_z=11, pml=2)
    assert grid.courant == 0.35
    if b == 2.4:
        assert material.dispersion is None and material.poles is None
        torch.testing.assert_close(net(eps, slab=slab).metric.octants, t, rtol=0, atol=0)
    else:
        strengths = material.dispersion
        assert isinstance(strengths, Strengths) and strengths.w2 == net.w2 and strengths.m == net.m
        cap, w = net.cap, [v.detach().double() for v in strengths.values]
        assert [tuple(v.shape) for v in w] == [(1, 4, p, 8, 8) for p in (15, 15, 14)]
        assert all((v >= 0).all() and v[:, :, :4].count_nonzero() == 0 for v in w) and w[0].max() > 1

        def load(values):  # r_e sigma_e of the pole cap
            inv = cap.inv.view(1, -1, 1, 1, 1).to(values[0])
            rows = cap.row_bound(t.detach().double())
            return torch.stack([(r * (v * inv).sum(1)).max() for r, v in zip(rows, values)]).max().item()

        print(device, "pole cap load", load(w), "of 1")
        assert load(w) <= 1 + 1e-6
        # Eight times the strengths violate the bound, and the cap restores it.
        large = [8 * v for v in w]
        capped = cap.apply(t.detach().double(), large)
        assert load(large) > 1 and load(capped) <= 1 + 1e-12
        assert all((c <= v).all() for c, v in zip(capped, large))
        # One dispersive medium: the same poles as one weight per edge, as the engine steps them.
        poles = material.poles
        assert isinstance(poles, Lorentz) and len(poles.coefficients) == 3 and poles.m == net.m
        for q, (strength, w2) in zip((0, 1, 3), poles.coefficients):
            assert w2 == net.w2[q]
            for weight, value in zip(poles.weights, strengths.values):
                torch.testing.assert_close(strength * weight, value[:, q], rtol=1e-4, atol=1e-6)
        with pytest.raises(ValueError, match="410"):
            material.grid(48, (0.40, 0.66), source_z=3, monitor_z=11, pml=2)
    wave = torch.linspace(-1, 1, grid.steps, device=device)
    sim = DifferentiableSimulation(
        grid, operator="hodge", wave=wave, engine="cuda" if device == "cuda" else "torch", chunk=16
    )
    field = sim(metric=material.metric, poles=material.poles)
    (gradient,) = torch.autograd.grad(field.abs().square().sum(), rho)
    assert torch.isfinite(field).all() and torch.isfinite(gradient).all() and gradient.norm() > 0


@pytest.mark.parametrize("b", ["SiN", "TiO2"])
def test_pole_cap_bounds_the_complete_scheme(b):
    """Largest Ritz value of the complete operator with poles, by the engine's independent estimate."""
    from types import SimpleNamespace

    from torchfdtd.hodge.stability import pole_ratio

    net = Closure.from_pretrained("general").double()
    eps, s, slab = device_volume(net, blocks(7, dtype=torch.float64), 1.0, b, 12, 12)
    material = net(eps, s, slab=slab)
    grid = material.grid(48, (0.75, 0.9), source_z=3, monitor_z=11, pml=2)
    scales, pairs, _ = material.metric.assemble(SimpleNamespace(grid=grid, device=eps.device, dtype=eps.dtype))

    def ratio(values):
        poles = Strengths(net.w2, tuple(values), net.m).lorentz()
        return pole_ratio(grid, scales, pairs, poles).max().item()

    t, values = material.metric.octants, material.dispersion.values
    large = [8 * v for v in values]
    ratios = ratio(values), ratio(large), ratio(net.cap.apply(t, large))
    print(b, "dt^2 lambda_max / 4 of the model, of 8 times its strengths, and of those capped", ratios)
    assert ratios[0] < net.cap.tau and ratios[1] > 1 and ratios[2] < net.cap.tau


def test_homogeneous_medium_is_not_corrected():
    net = Closure.from_pretrained("general").double()
    for medium in (1.0, 2.9, "SiN", "TiO2"):
        eps_inf, strengths = net.medium(medium)
        eps, s = net.mix(torch.ones(1, 18, 18, 18, dtype=torch.float64), 1.0, medium)
        material = net(eps, s)
        t = material.metric.octants
        expected = torch.zeros_like(t)
        expected[:, :, :, :3] = 1 / eps_inf
        torch.testing.assert_close(t, expected, rtol=1e-10, atol=1e-12)
        if isinstance(medium, str):
            for value, planes in zip(material.dispersion.values, (slice(1, -1), slice(1, -1), slice(None))):
                expected = torch.tensor(strengths, dtype=torch.float64).view(1, 4, 1, 1, 1).expand_as(value)
                torch.testing.assert_close(value[:, :, planes], expected[:, :, planes], rtol=1e-10, atol=0)
        else:
            assert material.poles is None


def test_two_dispersive_media_need_strengths_per_pole():
    net = Closure.from_pretrained("general")
    eps, s, slab = device_volume(net, blocks(3), "SiO2", "HfO2", 12, 12)
    material = net(eps, s, slab=slab)
    assert isinstance(material.dispersion, Strengths)
    with pytest.raises(ValueError, match="more than one dispersive medium"):
        material.poles
    with pytest.raises(ValueError, match="uniform, nondispersive layers"):
        net(eps, s, slab=(slab[0] + 3, slab[1]))
    with pytest.raises(ValueError, match="index up to 3.5"):
        net(torch.full((1, 18, 24, 24), 3.6**2))
    with pytest.raises(ValueError, match="nonnegative"):
        net(eps, -s, slab=slab)


def test_density_derivative_in_double():
    """Octants and capped strengths of two dispersive media against a central difference."""
    net = Closure.from_pretrained("general").double()
    gen = torch.Generator().manual_seed(11)
    rho = (0.2 + 0.6 * torch.rand(1, 6, 18, 18, generator=gen, dtype=torch.float64)).requires_grad_()
    direction = torch.randn(rho.shape, generator=gen, dtype=torch.float64)
    weights = None

    def objective(x):
        nonlocal weights
        eps, s, slab = device_volume(net, x, "SiO2", "TiO2", 6, 6)
        material = net(eps, s, slab=slab)
        parts = [material.metric.octants, *material.dispersion.values]
        if weights is None:
            weights = [torch.randn(p.shape, generator=gen, dtype=torch.float64) for p in parts]
        return sum((p * w).sum() for p, w in zip(parts, weights))

    (gradient,) = torch.autograd.grad(objective(rho), rho)
    h = 1e-6
    with torch.no_grad():
        difference = (objective(rho + h * direction) - objective(rho - h * direction)) / (2 * h)
    error = abs((gradient * direction).sum().item() - difference.item()) / abs(difference.item())
    print("directional derivative", error)
    assert error < 1e-7


@pytest.mark.cuda
@gpu
def test_cpu_matches_cuda(monkeypatch):
    # TF32 convolutions, the CUDA default, move the corrections by 7e-4 and the octants by 5e-5.
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    net = Closure.from_pretrained("general")
    eps, s, slab = device_volume(net, blocks(5), "Al2O3", "TiO2", 12, 12)
    cpu = net(eps, s, slab=slab)
    cuda = net.cuda()(eps.cuda(), s.cuda(), slab=slab, preparation_dtype=torch.float64)
    errors = [relative(cuda.metric.octants.cpu(), cpu.metric.octants)]
    errors += [relative(a.cpu(), b) for a, b in zip(cuda.dispersion.values, cpu.dispersion.values)]
    print("CPU vs CUDA octants and strengths", errors)
    assert max(errors) < 2e-6


@screened
@pytest.mark.cuda
@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pole_solver_matches_engine(dtype):
    """One dispersive medium: per-pole kernels and their transpose against the engine's shared weight."""
    from pole_solver import PoleSolver

    sv.install(360, 24, 480, [530, 650, 760])
    net = Closure.from_pretrained("general").to("cuda", dtype)
    solver = PoleSolver(net.w2, net.m, dtype=dtype)
    rho = blocks(21, (1, 18, 24, 24), "cuda", dtype).requires_grad_()

    def material():
        eps, s, slab = device_volume(net, rho, 1.0, "SiN")
        return net(eps, s, slab=slab)

    mat = material()
    profile = solver.profile([(0, 0, 0.0, 1.0, 0.0)])[None]
    expected_empty = solver.run(mat.metric.octants, profile)
    actual = solver.run(mat.metric.octants, profile, mat.dispersion.values)
    assert relative(actual, expected_empty) > 1e-2
    (da,) = torch.autograd.grad(actual.abs().square().sum(), rho)
    mat = material()
    grid = mat.grid(solver.g.steps, (0.53, 0.65, 0.76))
    x = torch.arange(1, grid.steps + 1, dtype=torch.double) / grid.steps
    taper = torch.where(x < 0.6, 1.0, 0.5 * (1 + torch.cos(torch.pi * (x - 0.6) / 0.4)))
    sim = DifferentiableSimulation(grid, operator="hodge", wave=solver.sim.wave, taper=taper, engine="cuda")
    expected = sim(metric=mat.metric, poles=mat.poles)
    (db,) = torch.autograd.grad(expected.abs().square().sum(), rho)
    errors = relative(actual, expected), relative(da, db)
    print(dtype, "per-pole solver vs engine, field and density gradient", errors)
    assert db.norm() > 0 and max(errors) < (5e-5 if dtype == torch.float32 else 1e-11)


@pytest.mark.cuda
@gpu
def test_pole_solver_two_media_derivative():
    """Two dispersive media in double: the transposed run against a central difference."""
    from pole_solver import PoleSolver

    sv.install(240, 16, 480, [550, 700])
    net = Closure.from_pretrained("general").to("cuda", torch.float64)
    solver = PoleSolver(net.w2, net.m, dtype=torch.float64, chunk=8)
    gen = torch.Generator().manual_seed(4)
    rho = (0.2 + 0.6 * torch.rand(1, 12, 24, 24, generator=gen, dtype=torch.float64)).cuda().requires_grad_()
    direction = torch.randn(rho.shape, generator=gen, dtype=torch.float64).cuda()
    profile = solver.profile([(0, 0, 0.0, 0.6, 0.8), (1, 0, 0.3, 0.5, -0.2)])[None]

    def objective(x):
        eps, s, slab = device_volume(net, x, "SiO2", "HfO2")
        material = net(eps, s, slab=slab)
        return solver.run(material.metric.octants, profile, material.dispersion.values).abs().square().sum()

    (gradient,) = torch.autograd.grad(objective(rho), rho)
    h = 1e-6
    with torch.no_grad():
        difference = (objective(rho + h * direction) - objective(rho - h * direction)) / (2 * h)
    error = abs((gradient * direction).sum().item() - difference.item()) / abs(difference.item())
    print("per-pole solver directional derivative", error)
    assert error < 1e-7


@pytest.mark.cuda
@gpu
def test_held_out_orders():
    """Four stored held-out structures through splg and the per-pole solver.

    The stored orders come from another GPU model. The network runs with TF32 convolutions, whose rounding
    differs between GPU models and moves the orders by up to 2e-3 of the largest one (docs/VALIDATION.md).
    """
    import validate_v2

    rows = validate_v2.held()
    for row in rows:
        print(row)
    assert {row["set"] for row in rows} == {"unseen structures", "unseen indices", "silicon"}
    assert any(row["b"] == "SiN" for row in rows) and any(row["a"] == "SiO2" for row in rows)
    assert all(row["max_difference"] < validate_v2.TOLERANCE for row in rows)
