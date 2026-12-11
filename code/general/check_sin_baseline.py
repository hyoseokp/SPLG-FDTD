"""Classical baseline of the silicon-nitride study with the edge-centred average: error on the 48 held-out stacks of
 (a) the octant model used there, (b) the same model rescaled so that the assembled diagonal and the pole weight of every edge
come from its own 60 nm cell, (c) the trained closure."""
import json, os, sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]
os.environ["LH_LAMBDAS_NM"] = (CODE.parent / "rp" / "lambdas50.txt").read_text().strip()
os.environ["LH_PERIOD_NM"] = "2400"
sys.path.insert(0, str(CODE))
sys.argv = sys.argv[:1]
import numpy as np, torch
import torch.nn.functional as F
import train_sin as ts, sin, common as cm, metrics as mt, yee3d_torch as yt, tio2
dev = "cuda"
co = ts.Coarse(dev)
net = ts.ClosureSiN(64, 4).to(dev).eval()
net.load_state_dict(torch.load(CODE.parent / "runs_pod/closure_sin/closure.pt", map_location=dev))
rho, truth, o20, o10, seed, meta = ts.load(CODE.parent / "data_sin")
va = np.flatnonzero(seed % 10 == 0)[:48]
mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 60, cm.LAMBDAS_NM)), 2 * ts.KEEP + 1).numpy()
EREF = float(sin.n_sin(np.array([sin.LAMBDA_REF_NM]))[0] ** 2)


def edge_means(eps, rh):
    """Per component: inverse permittivity at the reference wavelength and slope d eps / d rho of the edge-centred cell."""
    sm = F.pad(tio2._smoothed(eps, 0.5)[:, None], (0, 0, 0, 0, 1, 1), mode="replicate")[:, 0]
    c = sm[:, 1:-1]
    g = [0.5 * (c.roll(-1, 3) - c.roll(1, 3)), 0.5 * (c.roll(-1, 2) - c.roll(1, 2)), 0.5 * (sm[:, 2:] - sm[:, :-2])]
    f = torch.stack([eps, 1 / eps, rh, rh / eps ** 2, *g], 1)
    f = F.pad(F.pad(f, (2, 2, 2, 2, 0, 0), mode="circular"), (0, 0, 0, 0, 2, 3), mode="replicate")
    al, ac = eps.new_tensor([0., 0, 1, 1, 1]) / 3, eps.new_tensor([.5, 1, 1, .5, 0]) / 3
    out = []
    for c in range(3):
        w = [al if a == c else ac for a in range(3)]
        k = (w[2][:, None, None] * w[1][None, :, None] * w[0][None, None, :])[None, None].expand(7, 1, 5, 5, 5)
        m = F.conv3d(f if c < 2 else f[:, :, :-3], k, stride=3, groups=7)
        nn = m[:, 4:].square().sum(1)
        n2 = torch.where(nn > 1e-16, m[:, 4 + c].square() / nn.clamp_min(1e-16), torch.zeros_like(nn))
        kk = n2 * m[:, 1] + (1 - n2) / m[:, 0]
        out.append((kk, (n2 * m[:, 3] + (1 - n2) * m[:, 2] / m[:, 0] ** 2) / kk ** 2))
    return out


def edge_corrected(r, T):
    Z, P = r.shape[1], T.shape[1]
    up = T[0, :, 0, 0, 0, 0]
    kair = int((up > 0.999).nonzero()[0])                            # first node plane with air above
    rh = torch.zeros(1, 3 * (P - 1), *r.shape[2:], device=dev)
    rh[:, 3 * ts.SLAB0:3 * ts.SLAB0 + Z] = r
    eps = cm.EPS_SIO2 + rh * (EREF - cm.EPS_SIO2)
    eps[:, 3 * kair:] = 1.0
    T = T.clone()
    T[:, 0, 4:], T[:, -1, :4] = T[:, 0, :4], T[:, -1, 4:]
    e = edge_means(eps, rh)
    kd = [1 / (1 / k + b * (co.eps_inf - EREF)) for k, b in e]
    ax, ay, az = [(a / b).sqrt() for a, b in zip(kd, yt.oct_diagonals(T))]
    X, Y = (ax, ax.roll(1, 3)), (ay, ay.roll(1, 2))
    Zz = (torch.cat([az, az[:, -1:]], 1), torch.cat([az[:, :1], az], 1))
    A = torch.stack([torch.stack([X[o & 1] ** 2, Y[o >> 1 & 1] ** 2, Zz[o >> 2] ** 2, X[o & 1] * Y[o >> 1 & 1], X[o & 1] * Zz[o >> 2],
                                  Y[o >> 1 & 1] * Zz[o >> 2]], 2) for o in range(8)], 2)
    return (T * A).contiguous(), [b.contiguous() for _, b in e], kair


R = {k: [] for k in ("octants", "edge_corrected", "learned", "yee20", "yee20_vs_o10")}
with torch.no_grad():
    for j, i in enumerate(va):
        r, t = rho[i:i + 1].to(dev).float(), truth[i:i + 1].to(dev)
        T, W = co.classical(r)
        err = lambda T, W: mt.rel_error(co.orders(T, [w.contiguous() for w in W]), t, mask).cpu()
        R["octants"].append(err(T, W))
        Te, We, kair = edge_corrected(r, T)
        R["edge_corrected"].append(err(Te, We))
        R["learned"].append(err(*ts.apply_closure(net, r, T, W, co.eps_inf)))
        R["yee20"].append(mt.rel_error(o20[i:i + 1].to(dev), t, mask).cpu())
        R["yee20_vs_o10"].append(mt.rel_error(o10[i:i + 1].to(dev), t, mask).cpu())
        if j % 8 == 7:
            print(j + 1, "kair", kair, {k: round(float(torch.cat(v).mean()), 4) for k, v in R.items()}, flush=True)
json.dump({k: torch.cat(v).mean(1).tolist() for k, v in R.items()}, open(CODE.parent / "runs_local/general/sin_baseline.json", "w"))
