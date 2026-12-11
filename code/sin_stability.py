"""Largest eigenvalue of the complete lossless 60 nm SiN scheme, Lorentz poles included, for the lens designs and the held-out stacks.

The leapfrog advances (e, p_q) and (h, j_q) in turn. In energy variables one half is D, the other -D^T, with
    D D^T = G K G^T + diag(0, w0_q^2),    G = [N0^1/2 C ; -(S_q W)^1/2 M],
and the scheme is stable iff dt^2 |D|^2 / 4 < 1. Lanczos iteration on the similar operator N0 (...) in the N0^-1 inner product.
Absorbing layers are left out. usage: python sin_stability.py PACK.npz OUT.json   (one process per domain: python sin_stability.py PACK.npz OUT.json KEY)"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PACK, OUT = sys.argv[1], Path(sys.argv[2])
Z = np.load(PACK)
CASES = json.loads(str(Z["cases"]))
if len(sys.argv) == 3:
    res = {}
    for key in sorted({c["key"] for c in CASES}, key=lambda k: int(k.split("_")[0])):
        L, H = key.split("_")
        env = dict(os.environ, LH_PERIOD_NM=L, LH_SIN_H=H, LH_SIN_T_FS="130", LH_LAMBDAS_NM="540", LH_CLOSURE_TILE="64" if int(L) > 5000 else "0")
        subprocess.run([sys.executable, __file__, PACK, str(OUT), key], env=env, check=True)
    sys.exit()

import torch  # noqa: E402

import train_sin as ts  # noqa: E402
import sin  # noqa: E402
import yee3d_torch as yt  # noqa: E402
from yee3d_torch import apply_K, stencil, xm, xp, ym, yp  # noqa: E402

dev = "cuda"
F = json.load(open(Path(__file__).with_name("k0n0_coarse_sin.json")))["60"]
EPS, COEF, _ = sin.fit_poles(60, F["dt"])


def lanczos(T, W, top=None, steps=160):
    """(largest Ritz value, residual) of dt^2 D D^T / 4. W None: no poles. top: conducting plane at this node plane."""
    P, NY, N = T.shape[1], T.shape[-2], T.shape[-1]
    if top is not None:
        T, P = T[:, :top + 1], top + 1
        W = None if W is None else [W[0][:, :P], W[1][:, :P], W[2][:, :P - 1]]
    kd = yt.k_diagonals(T)
    g = torch.Generator(dev).manual_seed(0)
    q = COEF if W is not None else []
    sw = [[(S * w).sqrt() for w in W] for S, _ in q]
    shapes = [P - 1, P - 1, P] + [P, P, P - 1] * len(q)
    mask = torch.ones(1, P, 1, 1, device=dev)
    mask[:, 0] = mask[:, -1] = 0

    def Hop(v):                                                        # D D^T without the leading N0
        hx, hy, hz = v[:3]
        gx, gy = torch.zeros_like(hz), torch.zeros_like(hz)
        gx[:, 1:-1] = (hz - ym(hz))[:, 1:-1] - (hy[:, 1:] - hy[:, :-1])
        gy[:, 1:-1] = (hx[:, 1:] - hx[:, :-1]) - (hz - xm(hz))[:, 1:-1]
        gz = (hy - xm(hy)) - (hx - ym(hx))
        G = [gx, gy, gz]
        if q:
            for c, ax in enumerate("xyz"):
                s = stencil(sum(sw[i][c] * v[3 + 3 * i + c] for i in range(len(q))), F["m"], ax)
                G[c] = G[c] - (s * mask if c < 2 else s)
        ex, ey, ez = apply_K(*G, T, kd, None, F["k0"])
        ex, ey = ex * mask, ey * mask
        out = [(yp(ez) - ez) - (ey[:, 1:] - ey[:, :-1]), (ex[:, 1:] - ex[:, :-1]) - (xp(ez) - ez), (xp(ey) - ey) - (yp(ex) - ex)]
        if q:
            me = [stencil(e, F["m"], ax) for e, ax in zip((ex, ey, ez), "xyz")]
            out += [w2 * v[3 + 3 * i + c] - sw[i][c] * me[c] for i, (_, w2) in enumerate(q) for c in range(3)]
        return out

    Nop = lambda u: [stencil(a, F["n0"], ax) for a, ax in zip(u[:3], "xyz")] + list(u[3:])
    dot = lambda a, b: math.fsum(float((x.double() * y.double()).sum()) if x.numel() < 2 ** 26 else
                                 math.fsum(float((s.double() * t.double()).sum()) for s, t in zip(x[0], y[0])) for x, y in zip(a, b))
    u = [torch.randn(1, p, NY, N, device=dev, generator=g) for p in shapes]
    v = Nop(u)
    b = math.sqrt(dot(u, v))
    u, v = [x / b for x in u], [x / b for x in v]
    al, be, up = [], [], None
    for _ in range(steps):
        w = Hop(v)
        a_ = dot(w, v)
        w = [x - a_ * y for x, y in zip(w, u)] if up is None else [x - a_ * y - be[-1] * z for x, y, z in zip(w, u, up)]
        vn = Nop(w)
        b = math.sqrt(dot(w, vn))
        al.append(a_), be.append(b)
        up, u, v = u, [x / b for x in w], [x / b for x in vn]
    M = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
    lam, s = np.linalg.eigh(M)
    f = F["dt"] ** 2 / 4
    return float(lam[-1] * f), float(abs(be[-1] * s[-1, -1]) * f)


def octant_min(T):
    """Smallest eigenvalue of T_o scaled to unit diagonal, over all octant tensors (closed form)."""
    out = 1.0
    for t in T[0]:
        xx, yy, zz, xy, xz, yz = t.double().unbind(1)
        a, b, c = xy / (xx * yy).sqrt(), xz / (xx * zz).sqrt(), yz / (yy * zz).sqrt()
        p = ((a * a + b * b + c * c) / 3).sqrt()
        r = torch.where(p > 1e-12, a * b * c / p.clamp(min=1e-12) ** 3, torch.zeros_like(p)).clamp(-1, 1)
        out = min(out, float((1 + 2 * p * torch.cos(torch.acos(r) / 3 + 2 * math.pi / 3)).min()))
    return out


if __name__ == "__main__":
    key = sys.argv[3]
    here = Path(__file__).parent
    ar = json.load(open(here / "_closure_sin" / "args.json"))
    net = ts.ClosureSiN(ar["width"], ar["depth"]).to(dev).eval()
    net.load_state_dict(torch.load(here / "_closure_sin" / "closure.pt", map_location=dev))
    P = yt.Grid(60, F["dt"]).nz + 1
    import common as cm
    k_air = cm.grid_spec(60)["k_air"]
    rows = json.load(open(OUT)) if OUT.exists() else []
    with torch.no_grad():
        for c in [c for c in CASES if c["key"] == key]:
            if any(r["name"] == c["name"] and r["arm"] == c["arm"] for r in rows):
                continue
            s = c["shape"]
            d = Z[c["data"]]
            d = np.unpackbits(d, count=int(np.prod(s))).reshape(s) if c["quarter"] else d.astype(np.float32)   # designs are binary
            q = torch.tensor(d, device=dev).repeat_interleave(c["repeat"], 0)
            if c["quarter"]:
                q = torch.cat([q.flip(-1), q], -1)
                q = torch.cat([q.flip(-2), q], -2)
            rho = q[None].float()
            T, W = sin.coarse_classical_fast(rho, EPS, P)
            if c["arm"] == "learned":
                T, W = ts.apply_closure(net, rho, T, W, EPS)
            del rho, q
            torch.cuda.empty_cache()
            kd = yt.k_diagonals(T)
            r = dict(name=c["name"], arm=c["arm"], key=key, W_max=max(float(w.max()) for w in W), W_min=min(float(w.min()) for w in W),
                     K_min=min(float(k.min()) for k in kd), octant_min=octant_min(T))
            del kd
            r["fields"], r["fields_res"] = lanczos(T, None)
            r["full"], r["full_res"] = lanczos(T, W)
            r["below_air"], r["below_air_res"] = lanczos(T, W, top=k_air - 1)
            rows.append(r)
            print(json.dumps(r), flush=True)
            json.dump(rows, open(OUT, "w"), indent=1)
            del T, W
            torch.cuda.empty_cache()
