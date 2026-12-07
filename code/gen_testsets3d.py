"""Canonical volumetric test structures (none produced by the training generator): spheres, cones and pyramids,
woodpiles, slanted and stacked gratings, and lattices at the held-out periods 300, 400, 600 and 800 nm.
Densities (72, 240, 240) on 10 nm voxels in the 720 nm slab; usage: python gen_testsets3d.py OUT.npz"""
import sys

import numpy as np
import torch

import vol3d

n, Z = 240, vol3d.NZV
c = (np.arange(n) + 0.5) * 10.0                       # nm, cell centres
zc = (np.arange(Z) + 0.5) * 10.0
X, Y = np.meshgrid(c, c)                              # [y, x]


def lattice(pitch, f):
    """Stack of 2D cross-sections f(xl, yl, z) of one lattice cell (local coordinates centred in the cell)."""
    xl = (X % pitch) - pitch / 2
    yl = (Y % pitch) - pitch / 2
    return np.stack([f(xl, yl, z) for z in zc]).astype(float)


def canonical3d():
    s = {}
    s["spheres_p400_r150"] = lattice(400, lambda x, y, z: x ** 2 + y ** 2 + (z - 360) ** 2 < 150 ** 2)
    s["spheres_p600_r250"] = lattice(600, lambda x, y, z: x ** 2 + y ** 2 + (z - 360) ** 2 < 250 ** 2)
    s["cones_p400"] = lattice(400, lambda x, y, z: np.hypot(x, y) < 180 * (1 - z / 760))
    s["cones_p800_inverted"] = lattice(800, lambda x, y, z: np.hypot(x, y) < 60 + 300 * z / 720)
    s["pyramids_p600"] = lattice(600, lambda x, y, z: np.maximum(abs(x), abs(y)) < 280 * (1 - z / 760))
    for p in (300, 600):                               # woodpile: 4 layers of bars, alternating x / y
        def wood(x, y, z, p=p):
            layer = int(z // 180)
            off = p / 2 if layer >= 2 else 0
            if layer % 2 == 0:
                return abs(((X + off) % p) - p / 2) < p / 4
            return abs(((Y + off) % p) - p / 2) < p / 4
        s[f"woodpile_p{p}"] = np.stack([wood(None, None, z) for z in zc]).astype(float)
    for ang in (20, 40):                               # slanted gratings, period 600 nm (shift per height)
        t = np.tan(np.radians(ang))
        s[f"slanted_p600_{ang}deg"] = np.stack([((X - t * z) % 600) < 300 for z in zc]).astype(float)
    s["stacked_gratings_p400_offset"] = np.stack([((X + (200 if z > 360 else 0)) % 400) < 160 for z in zc]).astype(float)
    s["posts_p300_w200"] = lattice(300, lambda x, y, z: (abs(x) < 100) & (abs(y) < 100))
    s["holes_p400_r120"] = 1 - lattice(400, lambda x, y, z: np.hypot(x, y) < 120)
    s["tapered_posts_p800"] = lattice(800, lambda x, y, z: np.hypot(x, y) < 250 - 150 * z / 720)
    s["film_full"] = np.ones((Z, n, n))
    s["film_half_bottom"] = np.stack([np.full((n, n), float(z < 360)) for z in zc])
    s["bilayer_film_grating"] = np.stack([np.ones((n, n)) if z < 240 else (X % 600 < 300).astype(float) for z in zc])
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in s.items()}


if __name__ == "__main__":
    s = canonical3d()
    np.savez_compressed(sys.argv[1], names=np.array(list(s)), rho=np.stack([v.numpy() for v in s.values()]).astype(np.float16))
    for k, v in s.items():
        print(f"{k:30s} fill {float(v.mean()):.3f}")
