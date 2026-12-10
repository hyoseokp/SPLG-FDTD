"""Largest phase-velocity error of the fixed 60 nm stencils in media n = 1 ... 3.6, for at least MIN_PPW cells per wavelength."""
import json
import numpy as np
import solver as sv
from disp_theory import ball, omegas


def error(fit, n, ppw):
    k = ball(2 * np.pi / ppw, 24, 12, 12)
    w, *_ = omegas(k, np.array(fit["k0"]), np.array(fit["n0"]), fit["dt"] / n)
    return float(np.abs(w / np.linalg.norm(k, axis=1)[:, None] - 1).max())


def main():
    f = json.load(open(sv.CODE / "k0n0_coarse_sin.json"))["60"]
    print("(5) stencil error:", {n: round(error(f, n, max(sv.MIN_PPW, 410 / 60 / n)), 4) for n in (1.0, 1.444, 1.8, 2.1, 2.5, 3.0, 3.48)})


if __name__ == "__main__":
    main()
