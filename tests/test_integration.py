"""Executable comparisons with the original solvers. No training data needed."""

import json
import sys
from pathlib import Path

import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "general"))
import reference_solver as reference
import solver as sv
from splg import Closure
from splg.api import SIN, M
from torchfdtd import DifferentiableSimulation
from torchfdtd.hodge import GENERAL, classical

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA and CuPy required")


@pytest.fixture(autouse=True)
def restore_paper_globals(monkeypatch):
    # The frozen reproduction code installs a geometry and pulse process-wide.
    import common as cm
    import sin
    import yee3d_torch as yt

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
    monkeypatch.setattr(yt, "source_waveform", yt.source_waveform)
    monkeypatch.setattr(sin, "H_NM", sin.H_NM)
    monkeypatch.setattr(sin, "CLAD_NM", sin.CLAD_NM)


def relative(x, y):
    return ((x.detach() - y.detach()).norm() / y.detach().norm().clamp_min(1e-30)).item()


def test_bundled_general_checkpoint(tmp_path, monkeypatch):
    import hashlib

    path = CODE / "general/models/L0/last.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "9c4e202db735d006bf1b117258672f008d7590cda6dc693410a06d655f5330ec"
    )
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["it"] == 4000 and data["args"] == json.loads(path.with_name("args.json").read_text())
    assert data["stencils"] == json.loads((CODE / "general/k0n0_60_0.42.json").read_text())
    monkeypatch.chdir(tmp_path)
    net = Closure.from_pretrained("general-l0")
    assert net.kind == "general-l0" and net.net.vanish and net.fit == GENERAL
    assert not net.training and all(not v.requires_grad for v in net.parameters())
    torch.testing.assert_close(net.net.state_dict(), data["net"], rtol=0, atol=0)
    with pytest.raises(FileNotFoundError, match="last.pt"):
        Closure.from_pretrained("general-l0", tmp_path / "last.pt")
    with pytest.raises(ValueError, match="general"):
        Closure.from_pretrained("unknown")


def test_without_pretrained_weights():
    eps = torch.full((1, 36, 12, 12), 2.0, dtype=torch.float64, requires_grad=True)
    m = Closure()(eps)
    assert m.fit == GENERAL
    grid = m.grid(17, (0.55, 0.66), source_z=3, monitor_z=8, pml=2)
    wave = torch.linspace(-1, 1, 17, dtype=eps.dtype)
    sim = DifferentiableSimulation(grid, operator="hodge", wave=wave, chunk=4)
    (grad,) = torch.autograd.grad(sim(metric=m.metric).abs().square().sum(), eps)
    assert grad.isfinite().all() and grad.norm() > 0
    fit = json.loads((CODE / "k0n0_coarse_sin.json").read_text())["60"]
    assert (SIN.k0, SIN.n0, M) == tuple(tuple(fit[k]) for k in ("k0", "n0", "m"))


@pytest.mark.cuda
@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_profiled_solver(dtype):
    from torchfdtd.hodge.profiles import ProfiledCUDA

    assert issubclass(sv.Solver, ProfiledCUDA), "Run cross-engine tests with SPLG_ENGINE=torchfdtd"
    sv.install(360, 16, 600, [550, 600, 700])
    fit = json.loads((CODE / "general/k0n0_60_0.42.json").read_text())
    gen = torch.Generator(device="cuda").manual_seed(44)
    eps = 1 + torch.rand(1, 126, 30, 30, device="cuda", dtype=dtype, generator=gen) * 3
    old = reference.classical(eps, 43)
    new = classical(eps)
    print(dtype, "Classical octants", relative(new, old))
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
    sim = DifferentiableSimulation(grid, operator="hodge", wave=ref.wave, engine="cuda")
    with pytest.warns(RuntimeWarning, match="Lanczos"):
        c = sim(metric=material.metric, poles=material.poles)
    db, dc = [torch.autograd.grad(z.abs().square().sum(), rho)[0] for z in (b, c)]
    errors = relative(c, b), relative(dc, db)
    print(dtype, "SiN field and density VJP", errors)
    assert max(errors) < (2e-5 if dtype == torch.float32 else 2e-12)


def test_refit_envelope_and_held_out_dispersion():
    import numpy as np
    from refit import refit
    from torchfdtd.hodge import Fit, phase_velocity

    with pytest.raises(ValueError):
        refit(50, 450, 0.7, (1, 2), 4)
    saved = json.loads((CODE.parent / "docs/validation/refit-50nm.json").read_text())
    fit = Fit(**saved["calibration"])
    assert fit.cfl(1.001) == pytest.approx(saved["cfl_ratio"])
    fit.validate(0.05, 0.40, (0.51,), 2.5)
    with pytest.raises(ValueError, match="wavelength"):
        fit.validate(0.05, 0.40, (0.45,), 2.5)
    dirs = np.random.default_rng(50).normal(size=(2048, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    v = phase_velocity(dirs * (2 * np.pi / 4), fit, 2.5)
    assert abs(v - 1).max() < 0.003


def test_l0_cpu_density_directional_derivative():
    # Stay away from the derivative kink at the vacuum cap during differencing.
    net = Closure.from_pretrained("general-l0").double()
    gen = torch.Generator().manual_seed(2026)
    eps = 1.8 + 1.6 * torch.rand((1, 36, 18, 15), generator=gen, dtype=torch.double)
    uniform = torch.full_like(eps, 2.25)
    torch.testing.assert_close(net(uniform).metric.octants, classical(uniform), rtol=0, atol=1e-13)
    with torch.no_grad():
        material = net(eps)
        assert material.poles is None and material.shape == (5, 6, 12)
        assert relative(material.metric.octants, classical(eps)) > 1e-3
        grid = material.grid(32, (0.55, 0.66), source_z=3, monitor_z=9, pml=2)
    wave = torch.randn(32, generator=gen, dtype=eps.dtype)
    sim = DifferentiableSimulation(grid, operator="hodge", wave=wave, chunk=8)

    head = net.net.head.weight.requires_grad_()

    def objective(volume, weight=head):
        mat = torch.func.functional_call(net, {"net.head.weight": weight}, (volume,))
        y = sim(metric=mat.metric)
        return y[:, :, 0].mean((-2, -1)).abs().square().mean()

    eps.requires_grad_()
    grad, dhead = torch.autograd.grad(objective(eps), (eps, head))
    direction = torch.randn(eps.shape, generator=gen, dtype=eps.dtype)
    h = 1e-5
    with torch.no_grad():
        fd = (objective(eps + h * direction) - objective(eps - h * direction)) / (2 * h)
    vjp = (grad * direction).sum()
    assert vjp.abs() > 1e-9
    print("L0 CPU directional derivative", relative(vjp, fd))
    torch.testing.assert_close(vjp, fd, rtol=2e-6, atol=1e-12)
    direction = torch.randn(head.shape, generator=gen, dtype=head.dtype)
    with torch.no_grad():
        fd = (objective(eps, head + h * direction) - objective(eps, head - h * direction)) / (2 * h)
    vjp = (dhead * direction).sum()
    assert vjp.abs() > 1e-9
    print("L0 CPU head directional derivative", relative(vjp, fd))
    torch.testing.assert_close(vjp, fd, rtol=2e-6, atol=1e-12)


@pytest.mark.cuda
@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_l0_paper_vs_public(dtype, monkeypatch, request):
    """Load both ways. Assemble the tensors, DFT and CPML independently."""
    import closure

    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    original = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(original))
    torch.set_float32_matmul_precision("highest")
    reference.install(360, 24, 480, [530, 650, 760])
    legacy, stencils = closure.load_net(CODE / "general/models/L0")
    legacy.to(dtype).requires_grad_(True)
    paper = reference.Solver(60, dtype=dtype, stencils=stencils)
    gen = torch.Generator().manual_seed(2026)
    eps = 1.8 + 2.7 * torch.rand((1, 126, 24, 24), generator=gen, dtype=dtype)
    cpu = Closure.from_pretrained("general-l0").to(dtype)
    cpu_octants = cpu(eps).metric.octants
    public = cpu.cuda().requires_grad_(True)
    eps = eps.cuda().requires_grad_()
    old = legacy(eps, reference.classical(eps, 43))
    material = public(eps)
    new = material.metric.octants
    profile = paper.profile([(0, 0, 0.0, 1.0, 0.0)])[None]
    expected = paper.run(old, profile)
    grid = material.grid(paper.g.steps, (0.53, 0.65, 0.76))
    x = torch.arange(1, grid.steps + 1, dtype=torch.double) / grid.steps
    taper = torch.where(x < 0.6, 1.0, 0.5 * (1 + torch.cos(torch.pi * (x - 0.6) / 0.4)))
    sim = DifferentiableSimulation(grid, operator="hodge", wave=paper.sim.wave, taper=taper, engine="cuda")
    actual = sim(metric=material.metric)
    db, *wb = torch.autograd.grad(expected.abs().square().sum(), (eps, *legacy.parameters()))
    dc, *wc = torch.autograd.grad(actual.abs().square().sum(), (eps, *public.parameters()))
    assert len(wb) == len(wc) == 11
    errors = (
        relative(new.cpu(), cpu_octants),
        relative(new, old),
        relative(actual, expected),
        relative(dc, db),
        max(relative(a, b) for a, b in zip(wc, wb)),
    )
    print(dtype, "L0 CPU vs CUDA, paper vs public octants, DFT, dε and worst dθ", errors)
    assert torch.isfinite(db).all() and db.norm() > 0
    assert all(e < (5e-5 if dtype == torch.float32 else 2e-11) for e in errors)


@pytest.mark.cuda
@gpu
def test_l0_symmetric_lattice(monkeypatch):
    """The near-zero averaged normal at seed 900012 magnifies FP32 summation differences."""
    import structures

    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    sv.install()
    eps, _, _ = structures.device(900012)
    eps = eps[None].cuda()
    net = Closure.from_pretrained("general-l0").cuda()
    with torch.no_grad():
        old = reference.classical(eps, 57)
        study = sv.classical(eps, 57)
        expected = net.net(eps, old)
        got = net(eps).metric.octants
    assert relative(study, old) < 1e-6
    assert relative(got, expected) < 1e-6


@gpu
def test_l0_fp64_preparation_lattice(monkeypatch):
    """Hold the network at FP32 and change only the classical preparation."""
    import structures

    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    sv.install()
    eps, _, _ = structures.device(910013, "gap")
    x = eps[None].cuda()
    model = Closure.from_pretrained("general-l0").cuda()
    with torch.no_grad():
        inputs = reference.classical(x.double(), x.shape[1] // 3 + 1).float()
        expected = model.net(x, inputs)
        actual = model(x, preparation_dtype=torch.float64).metric.octants
        double = model.double()(x.double()).metric.octants
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=5e-7)
    assert relative(actual.double(), double) < 2e-6


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_preparation_precision_preserves_gradient(device):
    generator = torch.Generator().manual_seed(48)
    x = 1.5 + torch.rand(1, 18, 24, 24, generator=generator)
    x = x.to(device).requires_grad_()
    model = Closure.from_pretrained("general-l0").to(device)
    material = model(x, preparation_dtype=torch.float64)
    t = material.metric.octants
    assert t.dtype == x.dtype and t.device == x.device
    (gradient,) = torch.autograd.grad(t.square().mean(), x)
    assert gradient.dtype == x.dtype and torch.isfinite(gradient).all() and gradient.norm() > 0
    if device == "cpu":
        torch.testing.assert_close(t, model(x).metric.octants, rtol=0, atol=0)
        classical_only = Closure()(x, preparation_dtype=torch.float64)
        torch.testing.assert_close(classical_only.metric.octants, classical(x.double()).float())
        with pytest.raises(ValueError, match="preparation_dtype"):
            model(x, preparation_dtype=torch.float16)
        with pytest.raises(ValueError, match="preparation_dtype"):
            model.double()(x.double(), preparation_dtype=torch.float32)
        with pytest.raises(ValueError, match="nondispersive"):
            Closure.from_pretrained("sin")(x, preparation_dtype=torch.float64)


def test_l0_cpu_symmetric_lattice():
    """Nearly cancelling normals should not turn into a different material in FP32."""
    import structures

    sv.install()
    eps, _, _ = structures.device(900012)
    net = Closure.from_pretrained("general-l0")
    with torch.no_grad():
        single = net(eps[None]).metric.octants
        double = net.double()(eps[None].double()).metric.octants
    assert single.dtype == torch.float32
    assert relative(single.double(), double) < 2e-6
    assert (single.double() - double).abs().max() < 5e-5


def test_l0_requires_complete_held_set(monkeypatch, tmp_path):
    import validate_l0

    rows = [{"seed": s} for s in (910001, 910000, 910002)]
    monkeypatch.setattr(validate_l0.train, "load", lambda *args: rows)
    assert [r["seed"] for r in validate_l0.held(tmp_path, "gap", 2)] == [910000, 910001]
    with pytest.raises(ValueError, match="910003"):
        validate_l0.held(tmp_path, "gap", 4)
    rows.append(rows[0])
    with pytest.raises(ValueError, match="910001"):
        validate_l0.held(tmp_path, "gap", 2)


def test_l0_double_cpu_report(tmp_path, monkeypatch, capsys):
    """The CPU path must honor the requested arithmetic and never report field solves."""
    import validate_l0

    dst = tmp_path / "material.json"
    command = [
        "validate_l0.py",
        "--cpu-materials",
        "--precision",
        "float64",
        "--groups",
        "si",
        "--count",
        "1",
        "--output",
        str(dst),
    ]
    monkeypatch.setattr(sys, "argv", [*command, "--orders", str(tmp_path / "unused.npz")])
    with pytest.raises(SystemExit, match="2"):
        validate_l0.main()
    assert "does not produce field orders" in capsys.readouterr().err
    assert not dst.exists()
    monkeypatch.setattr(sys, "argv", command)
    validate_l0.main()
    result = json.loads(dst.read_text())
    assert result["dtype"] == result["eigensolve_dtype"] == "float64"
    assert result["device"] == "cpu" and result["field_solves"] == 0
    (sample,) = result["samples"]
    assert sample["seed"] == 920000 and sample["valid_frequencies"] == 17
    assert 0 < sample["min_eig"] < sample["max_eig"] < sample["upper_bound"]


def test_general_checkpoint_contract(tmp_path):
    # Deserialization only. No learned performance is measured with synthetic weights.
    from splg.general import Closure as Network

    fit = json.loads((CODE / "general/k0n0_60_0.42.json").read_text())
    state = Network().state_dict()
    data = {"net": state, "stencils": fit, "args": {"no_vanish": True}}
    path = tmp_path / "last.pt"
    torch.save(data, path)
    net = Closure.from_pretrained("general-l0", path)
    assert not net.net.vanish and not net.training
    assert all(not v.requires_grad for v in net.parameters())
    for k, v in net.net.state_dict().items():
        torch.testing.assert_close(v, state[k])
    data["stencils"]["dt"] = 0.51
    torch.save(data, path)
    with pytest.raises(ValueError, match="calibration"):
        Closure.from_pretrained("general-l0", path)


def test_paper_profile_matches_legacy_cpml():
    import numpy as np
    import yee3d_torch as yt
    from engine import schedule

    sv.install(360, 24, 480, [530, 650, 760])
    material = Closure()(torch.full((1, 126, 24, 24), 2.0, dtype=torch.double))
    grid = material.grid(32, (0.53, 0.65, 0.76))
    project_grid = material.grid(32, grid.wavelengths, pml_profile="default")
    assert grid.pml_profile == "symmetric"
    assert not torch.equal(grid.cpml("cpu", torch.double)[0], project_grid.cpml("cpu", torch.double)[0])
    for dx in (10, 20, 60):
        if dx == 60:
            fit = json.loads((CODE / "general/k0n0_60_0.42.json").read_text())
        else:
            fit = json.loads((CODE / "k0n0_fine_sin.json").read_text())[str(dx)]
        legacy = yt.Simulation(yt.Grid(dx, fit["dt"]), "cpu", torch.double)
        paper = schedule(dx, fit, "cpu", torch.double, np.zeros_like)
        for got, want in zip(paper.cpml, legacy.cpml):
            torch.testing.assert_close(got.ravel(), want.ravel(), rtol=0, atol=1e-15)
        if dx == 60:
            for got, want in zip(grid.cpml("cpu", torch.double), legacy.cpml):
                torch.testing.assert_close(got.ravel(), want.ravel(), rtol=0, atol=1e-15)


def test_generate_only_held_sin_stacks(tmp_path):
    """A completed strided run resumes without starting CUDA or reusing different seeds."""
    import subprocess

    import numpy as np

    for seeds in ([0, 10], [20]):
        np.savez(tmp_path / f"shard_{seeds[0]:06d}.npz", seed=seeds)
    cmd = [sys.executable, str(CODE / "gen_data_sin.py"), str(tmp_path), "0", "3", "2"]
    subprocess.run([*cmd, "--seed-stride", "10"], check=True)
    assert not (tmp_path / "meta.json").exists()
    mismatch = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert mismatch.returncode != 0 and "Different seed list" in mismatch.stderr
    # Adding a shard must never relabel the old, incompatible fields.
    path = tmp_path / "meta.json"
    original = json.dumps({"plain": False, "T_fs": 130})
    path.write_text(original)
    resume = [*cmd, "--seed-stride", "10", "--plain"]
    failed = subprocess.run(resume, capture_output=True, text=True, check=False)
    assert failed.returncode != 0 and "plain in " in failed.stderr
    assert path.read_text() == original


@pytest.mark.parametrize("general", [True, False])
def test_sin_rejects_another_fifty_wavelength_grid(tmp_path, general):
    """Equal array sizes can still refer to different DFT frequencies."""
    import subprocess

    (tmp_path / "meta.json").write_text(json.dumps({"lambdas_nm": list(range(450, 500))}))
    output = tmp_path / "result.json"
    command = [
        sys.executable,
        str(CODE / "general/sin_per_wavelength.py"),
        str(CODE / "general/models/L0"),
        str(tmp_path),
        str(output),
    ]
    if not general:
        command = [
            sys.executable,
            str(CODE / "train_sin.py"),
            str(tmp_path),
            str(output),
            "--eval-only",
            str(CODE / "_closure_sin/closure.pt"),
        ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and "lambdas_nm" in result.stderr
    assert "does not match the SiN evaluation schedule" in result.stderr
    assert not output.exists()


def test_compare_sin_transfer_alignment(tmp_path):
    """Exercise result alignment without a solver or a substitute model."""
    import compare_sin_transfer as check
    import numpy as np

    wave = tmp_path / "transfer.json"
    common = {
        "lambdas": np.loadtxt(CODE / "lambdas50.txt", delimiter=",").tolist(),
        "seed": [240, 250],
        "truth": "richardson",
    }
    hashes = {"L0": "general-hash", "SiN": "sin-hash"}
    blank = np.zeros((2, 50))
    general = {
        **common,
        "model_sha256": hashes["L0"],
        "stack": ["1x3840", "mixed"],
        "valid": [False] * 8 + [True] * 42,
        "classical": blank.tolist(),
        "learned": blank.tolist(),
        "yee20": blank.tolist(),
    }
    wave.write_text(json.dumps(general))
    (tmp_path / "eval.json").write_text(json.dumps({**common, "model_sha256": hashes["SiN"]}))
    np.savez(
        tmp_path / "eval_raw.npz",
        families=["1x3840-asym", "mixed-d4"],
        classical_60nm=blank,
        learned=blank,
        yee20=blank,
    )
    values, valid, _, _ = check.read_pair(wave, tmp_path, common["seed"], hashes)
    values[1, 0, :8] = 1.0
    assert check.summarize(values, common["seed"], valid)["mean_error"]["L0"] == 0
    with pytest.raises(ValueError, match="seed order"):
        check.read_pair(wave, tmp_path, [250, 240], hashes)
    with pytest.raises(ValueError, match="checkpoint"):
        check.read_pair(wave, tmp_path, common["seed"], {**hashes, "SiN": "different"})


def test_sin_spectrum_with_general_checkpoint():
    """The 50 separate SiN runs use the original source, phasing and end profiles."""
    import common as cm
    import numpy as np
    import sin
    import yee3d_torch as yt
    from engine import paper_data

    sin.install()
    cm.PERIOD_NM = 2400
    wavelengths = np.loadtxt(CODE / "lambdas50.txt", delimiter=",")
    cm.LAMBDAS_NM = tuple(wavelengths)
    assert len(wavelengths) == 50
    assert (wavelengths >= sv.MIN_PPW * 60 * sin.n_sin(wavelengths)).sum() == 42
    fit = torch.load(CODE / "general/models/L0/last.pt", map_location="cpu", weights_only=True)["stencils"]
    fine = json.loads((CODE / "k0n0_fine_sin.json").read_text())
    for dx, pair in ((60, fit), (20, fine["20"]), (10, fine["10"])):
        original = yt.Simulation(yt.Grid(dx, pair["dt"]), "cpu")
        migrated = paper_data(dx, pair, "cpu")
        assert migrated.g.steps == original.g.steps
        assert migrated.g.n == 2400 // dx and migrated.g.nz == 6600 // dx
        torch.testing.assert_close(migrated.wave, original.wave, atol=1e-7, rtol=0)
        torch.testing.assert_close(migrated.dft, original.dft, atol=0, rtol=0)
        for a, b in zip(migrated.cpml, original.cpml, strict=True):
            torch.testing.assert_close(a.ravel(), b.ravel(), atol=0, rtol=0)


def test_paper_schedule_rejects_relabelled_or_unfitted_stencils():
    import numpy as np
    from engine import schedule

    row = json.loads((CODE / "k0n0_coarse_sin.json").read_text())["60"]
    for dx, candidate in ((20, row), (60, dict(row, dt=0.4)), (60, dict(row, k0=row["n0"]))):
        with pytest.raises(ValueError, match="calibration"):
            schedule(dx, candidate, "cpu", torch.double, np.zeros_like)


@pytest.mark.cuda
@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_uniform_sin_reverse_vs_checkpoint(dtype, monkeypatch):
    """Exercise the migration example, including warmup, capture and replay."""
    from torchfdtd.hodge import CUDAOptions

    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    net = Closure.from_pretrained("sin").to("cuda", dtype)
    rho = torch.full((1, 18, 24, 24), 0.4, dtype=dtype, device="cuda", requires_grad=True)
    with torch.no_grad():
        g = net(rho).grid(256, (0.52, 0.58, 0.65))
    t = torch.arange(g.steps, device=rho.device, dtype=dtype) - 32
    wave = torch.cos(2 * torch.pi * g.courant * g.dx * t / 0.58) * torch.exp(-((t / 10) ** 2))
    sim = DifferentiableSimulation(g, operator="hodge", wave=wave, engine="cuda", chunk=12)
    reverse = CUDAOptions(reverse=(11, 41), trace="device", graph=True, active=(14, 28))

    def solve(options):
        mat = net(rho)
        with pytest.warns(RuntimeWarning, match="Lanczos"):
            y = sim(metric=mat.metric, poles=mat.poles, cuda=options)
        power = y[:, :, 0].mean((-2, -1)).abs().square().mean()
        return y.detach(), torch.autograd.grad(power, rho)[0]

    baseline, expected = solve(None)
    assert expected.norm() > 0
    for _ in range(3):
        field, grad = solve(reverse)
        errors = relative(field, baseline), relative(grad, expected)
        print(dtype, "SiN reverse vs checkpoint field and density VJP", errors)
        assert max(errors) < (3e-5 if dtype == torch.float32 else 2e-12)


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_engine_strip_messages(world):
    """Check packing and rank order on CPU, including two directions to the same peer."""
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue

    from test_d4_dist_comm import FakeDist
    from torchfdtd.hodge import strips

    # Replace only the process group. Exercise the engine's actual drive,
    # pack, four P2P operations and unpack for both Yee staggerings.
    boxes = {(s, t): Queue() for s in range(world) for t in range(world)}

    class Comm(strips.NcclComm):
        def __init__(self, rank):
            self.rank, self.world = rank, world
            self.up, self.dn = (rank - 1) % world, (rank + 1) % world
            self.dist = FakeDist(rank, boxes)

    def check(rank):
        def steps():
            for name, planes in (("E", (5, 5, 4)), ("H", (4, 4, 5)), ("J", (5, 5, 4))):
                cells = world * 2
                start, stop = strips.strip_rows(cells, world, rank)
                full = tuple(
                    torch.arange(2 * p * cells * 7, dtype=torch.float64).view(2, p, cells, 7) + 10000 * i
                    for i, p in enumerate(planes)
                )
                gh = strips.GH
                local = tuple(torch.nn.functional.pad(x[..., start:stop, :], (0, 0, gh, gh)) for x in full)
                yield name, local
                index = torch.arange(start - gh, stop + gh) % cells
                for got, source in zip(local, full):
                    assert torch.equal(got, source.index_select(-2, index))

        Comm(rank).drive([(steps(), "cpu")])

    with ThreadPoolExecutor(max_workers=world) as pool:
        list(pool.map(check, range(world)))
    assert all(q.empty() for q in boxes.values())
