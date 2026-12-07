"""Minimum line / space of the random SiN layers (sin.random_sin): every binary layer must be invariant under opening
and closing with the disk of diameter sin.MINF_VOX voxels (no solid line or gap narrower than the limit); reports the
fraction of violating pixels, the stack / symmetry mix and the D4 symmetry of the D4 layers. usage: python test_sin_patterns.py [N_SEEDS]"""
import sys
from collections import Counter

import torch

import sin

r = sin.MINF_VOX / 2
R = int(r + 1)
d = torch.arange(-R, R + 1, dtype=torch.float32)
disk = ((d[None, :] ** 2 + d[:, None] ** 2) <= r * r + 1e-6).float()[None, None]
conv = lambda t: torch.nn.functional.conv2d(torch.nn.functional.pad(t[None, None], (R, R, R, R), mode="circular"), disk)[0, 0]
dil = lambda t: (conv(t) > 0.5).float()
ero = lambda t: (conv(t) > disk.sum() - 0.5).float()
fam, stacks, minf = Counter(), Counter(), Counter()
bad_open = bad_close = npix = nbin = 0
worst = asym = 0.0
for sd in range(int(sys.argv[1]) if len(sys.argv) > 1 else 400):
    rho, meta = sin.random_sin(sd)
    assert rho.shape[0] == sin.H_NM // sin.VOX_NM and 0 <= float(rho.min()) and float(rho.max()) <= 1
    fam[meta["sym"]] += 1
    stacks[meta["stack"]] += 1
    z = 0
    for lm in meta["layers"]:
        b = rho[z]
        z += lm["thickness_nm"] // sin.VOX_NM
        if "minf_nm" in lm:
            minf[lm["minf_nm"]] += 1
        if lm.get("kind") == "d4":
            asym = max(asym, float((sin._d4(b) - b).abs().max()))
        if not bool(((b == 0) | (b == 1)).all()) or lm.get("kind") in ("empty", "full"):
            continue
        nbin += 1
        o = int((dil(ero(b)) != b).sum())
        c = int((ero(dil(b)) != b).sum())
        bad_open, bad_close, npix = bad_open + o, bad_close + c, npix + b.numel()
        worst = max(worst, (o + c) / b.numel())
print("stacks", dict(stacks), "symmetry", dict(fam))
print("min feature (nm) of the patterned layers", dict(sorted(minf.items())))
print(f"binary layers {nbin}: pixels changed by opening {bad_open / npix:.2e}, by closing {bad_close / npix:.2e}, "
      f"worst layer {worst:.2e}")
print(f"D4 layers: max deviation from their D4 average {asym:.1e}")
print("PASS" if bad_open + bad_close == 0 and asym < 1e-6 else "FAIL")
