"""Scope check of the general network: index, wavelength, resolution and media rules."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from splg.applicability import check_applicability, main, refractive_index


def codes(result):
    return {i["code"] for i in result["issues"]}


def test_silicon_like_index_in_the_visible_is_too_coarse():
    r = check_applicability([3.48], [420, 700])
    assert not r["applicable"] and codes(r) == {"INSUFFICIENT_SPATIAL_RESOLUTION"}
    assert r["cells_per_wavelength_min"] == pytest.approx(420 / (3.48 * 60), abs=1e-3)
    assert r["issues"][0]["minimum_supported_wavelength_nm"] == pytest.approx(730.8)
    assert r["recommended_solver"] == "torchfdtd"


def test_silicon_like_index_in_the_near_infrared_fits():
    r = check_applicability([3.48, 1.45], [850, 1550])
    assert r["applicable"] and r["issues"] == []


def test_fitted_media_follow_their_dispersion():
    assert refractive_index("SiO2", 600) == pytest.approx(1.458, abs=1e-3)
    assert refractive_index("TiO2", 410) > refractive_index("TiO2", 1700)
    assert check_applicability(["SiO2", "TiO2"], [600, 1550])["applicable"]
    # TiO2 (n about 2.6) at 450 nm has 2.9 coarse cells per wavelength, below the 3.5 the validation keeps.
    assert codes(check_applicability(["TiO2"], [450])) == {"INSUFFICIENT_SPATIAL_RESOLUTION"}
    r = check_applicability(["TiO2"], [410, 1300])
    assert "WAVELENGTH_OUT_OF_RANGE" in codes(r)


@pytest.mark.parametrize(
    "media, waves, code",
    [
        ([4.0], [1550], "INDEX_OUT_OF_RANGE"),
        ([0.2 + 3j], [1550], "ABSORBING_MEDIUM"),
        (["Si"], [1550], "UNKNOWN_MEDIUM"),
        ([1.45], [380], "WAVELENGTH_OUT_OF_RANGE"),
    ],
)
def test_out_of_scope_inputs_are_named(media, waves, code):
    r = check_applicability(media, waves)
    assert not r["applicable"] and code in codes(r)


def test_command_line_exit_codes(capsys):
    assert main(["--media", "3.48", "--wavelengths", "1550"]) == 0
    assert main(["--media", "3.48", "SiO2", "--wavelengths", "420", "700"]) == 2
    assert "INSUFFICIENT_SPATIAL_RESOLUTION" in capsys.readouterr().out
