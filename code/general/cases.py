"""Test cases outside the training conditions, with reference runs at 20 and 10 nm.
  bloch    random devices under oblique Bloch illumination (air angle 15 - 60 deg at 1 um, random azimuth, s or p)
  guide    waveguide devices along z (device length 2.4 um, 3 um x 3 um cross-section, lateral absorber, mode source)
usage: python cases.py bloch|guide OUT_DIR [NAME ...]      one npz per case, resumes"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import solver as sv
import common as cm
import structures as ss
import waveguide as wg

ANGLES = (15, 30, 45, 60)
BLOCH = [(930000 + 10 * i + j, kind, ang) for i, ang in enumerate(ANGLES) for j, kind in enumerate(("train", "train", "gap", "si"))]


def bloch_case(seed, kind, ang):
    """(eps, theta (2,), polarization (2,) of the transverse E, meta)."""
    eps, _, meta = ss.device(seed, kind)
    g = torch.Generator().manual_seed(seed)
    phi = 2 * math.pi * float(torch.rand((), generator=g))
    p = seed % 2 == 1
    k = 2 * math.pi / 1000 * math.sin(math.radians(ang))
    th = np.array([k * math.cos(phi), k * math.sin(phi)]) * cm.PERIOD_NM
    pol = (math.cos(phi), math.sin(phi)) if p else (-math.sin(phi), math.cos(phi))
    meta.update(angle=ang, phi=phi, pol="p" if p else "s")
    return eps, th, pol, meta


def bloch_run(s, eps, th, pol, net=None):
    s.set_bloch(th[None])
    w = torch.tensor(pol, device=s.dev).view(1, 2, 1, 1) * s.bloch_phase()
    return s.orders(wg.solve(s, eps, w, net))[0]


def bloch_error(o, t, th, n_hi):
    """Mean relative error over the transverse amplitudes of the orders k + G propagating in air, per wavelength, and validity."""
    m = np.r_[0:sv.KEEP + 1, -sv.KEEP:0]
    q = 2 * np.pi * m / cm.PERIOD_NM
    kt = np.hypot(q[None, :] + th[0] / cm.PERIOD_NM, q[:, None] + th[1] / cm.PERIOD_NM)
    lam = np.array(cm.LAMBDAS_NM)
    mask = np.stack([kt < 0.98 * 2 * np.pi / l for l in lam])[:, None]
    e = np.sqrt((np.abs(o - t) ** 2 * mask).sum((1, 2, 3)) / np.maximum((np.abs(t) ** 2 * mask).sum((1, 2, 3)), 1e-30))
    return e, (lam >= sv.MIN_PPW * 60 * n_hi) & (np.hypot(*th) / cm.PERIOD_NM < 0.98 * 2 * np.pi / lam)


# ---------------------------------------------------------------- waveguide devices (x: width, y: thickness, z: propagation)
N, LG = 150, 2400                                              # lateral voxels, device length in nm
PLAT = dict(si=(3.48, 24, 11), tio2=(2.4, 36, 15), sin=(2.0, 50, 20))     # index, guide width and thickness in voxels
NAMES = ("si_coupler", "si_bend", "si_free0", "si_free1", "tio2_free0", "tio2_free1", "sin_free0", "sin_free1")


def guide_install(H=LG, T_fs=300.0, lam=np.linspace(1500, 1600, 11)):
    sv.install(H_nm=H, T_fs=T_fs, period_nm=20 * N, lam=lam)


def place(mask2, plat):
    """Voxels of an (Z, N) in-plane density mask2 (z, x) of the whole domain, extruded over the core thickness."""
    n1, _, h = PLAT[plat]
    e = torch.full((mask2.shape[0], N, N), cm.EPS_SIO2, device=mask2.device, dtype=mask2.dtype)
    y0 = N // 2 - h // 2
    core = (cm.EPS_SIO2 + mask2 * (n1 ** 2 - cm.EPS_SIO2))[:, None].expand(-1, h, -1)
    return torch.cat([e[:, :y0], core, e[:, y0 + h:]], 1)


def strip(center, w):
    m = torch.zeros(N)
    a = int(round(center - w / 2))
    m[a:a + w] = 1
    return m


def guide_case(name):
    """(eps, input cross-section, output cross-section, number of output modes)."""
    plat, kind = name.split("_")
    _, w, h = PLAT[plat]
    Z, z0, L = (cm.Z_HI_NM - cm.Z_LO_NM) // 20, -cm.Z_LO_NM // 20, cm.LAYER_NM // 20
    c = N / 2
    if kind == "coupler":                                         # two guides at a gap of 160 nm
        d = (w + 8) / 2
        g = torch.maximum(strip(c - d, w), strip(c + d, w))
        m = g[None].expand(Z, -1).clone()
        m[:z0] = strip(c - d, w)
        out, cnt, inp = g, 2, strip(c - d, w)
    elif kind == "bend":                                          # S-bend, 600 nm offset
        off = 30 * 0.5 * (1 - torch.cos(math.pi * torch.clamp((torch.arange(Z) + 0.5 - z0) / L, 0, 1)))
        x = torch.arange(N) + 0.5
        m = torch.clamp(w / 2 + 0.5 - (x[None] - (c - 15 + off[:, None])).abs(), 0, 1)
        inp, out, cnt = m[0], m[-1], 1
    else:                                                         # random freeform region between a guide and a wide guide
        g = torch.Generator().manual_seed(940000 + int(kind[-1]) + 10 * list(PLAT).index(plat))
        f = cm._periodic_gauss(torch.randn(1, L, 90, generator=g), 5.0)[0]
        m = strip(c, w)[None].expand(Z, -1).clone()
        inp = m[0].clone()
        m[z0 + L:] = strip(c, 2 * w)
        m[z0:z0 + L] = 0
        m[z0:z0 + L, N // 2 - 45:N // 2 + 45] = (f > -0.35 * f.std()).float()
        out, cnt = m[-1], 3
    full = place(m, plat)
    sec = lambda v: place(v[None], plat)[0]
    return full, sec(inp), sec(out), cnt


_LAUNCH = {}


def guide_amplitudes(s, name, case, ports, net=None):
    """Output mode amplitudes (F, modes) over the launched amplitude of the straight input guide on the same solver (on the 10 nm
    grid once per platform: the guides of a platform are shifted by whole cells there)."""
    eps, inp, _, _ = case
    pi, po = ports
    src, key = pi.source(s), (name.split("_")[0], s.dx)
    if s.dx != 10 or key not in _LAUNCH:
        _LAUNCH[key] = pi.amplitudes(s, wg.solve(s, inp[None].expand(eps.shape[0], -1, -1), src, net))[0, :, 0]
    return (po.amplitudes(s, wg.solve(s, eps, src, net))[0] / _LAUNCH[key][:, None]).detach().cpu().numpy()


if __name__ == "__main__":
    what, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if what == "bloch":
        sv.install()
        S = {dx: sv.Solver(dx) for dx in (20, 10)}
        for seed, kind, ang in BLOCH:
            f = out / f"bloch_{seed}.npz"
            if f.exists():
                continue
            t0 = time.time()
            eps, th, pol, meta = bloch_case(seed, kind, ang)
            o = {f"o{dx}": bloch_run(S[dx], eps, th, pol).cpu().numpy() for dx in (20, 10)}
            np.savez(f, meta=json.dumps(meta), theta=th, **o)
            print(f.name, meta["pol"], ang, f"{time.time() - t0:.0f} s", flush=True)
    else:
        for name in sys.argv[3:] or NAMES:
            f = out / f"guide_{name}.npz"
            if f.exists():
                continue
            t0 = time.time()
            guide_install()
            case = guide_case(name)
            ports = wg.Port(case[1], 1), wg.Port(case[2], case[3])
            o = {f"a{dx}": guide_amplitudes(sv.Solver(dx, sponge_nm=480), name, case, ports) for dx in (20, 10)}
            np.savez(f, neff=ports[1].neff(), lam=np.array(cm.LAMBDAS_NM), **o)
            print(name, "power in the output modes", np.round((np.abs(o["a10"]) ** 2).mean(0), 3), f"{time.time() - t0:.0f} s", flush=True)
