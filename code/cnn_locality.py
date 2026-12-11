"""Where the network correction acts: octant tensors and pole weights corrected together, only within / only beyond a
distance (in 30 nm octant blocks) of a material change. Same held-out stacks, solver and metric as static_octant.

usage: LH_LAMBDAS_NM=... python cnn_locality.py DATA OUT.npz --n 6"""
import static_octant as so
from static_octant import a, cm, dev, mt, np, sin, torch, ts, yt

CLASSES = ["mixed octant", "touching (<30 nm)", "30-60 nm", "60-90 nm", "beyond 90 nm"]

if __name__ == "__main__":
    rho, truth, o20, o10, seed, meta = ts.load(a.data)
    va = np.flatnonzero(seed % 10 == 0)[:a.n]
    mask = mt.crop_orders(torch.tensor(mt.propagating_mask(cm.PERIOD_NM // 60, cm.LAMBDAS_NM)), 2 * ts.KEEP + 1).numpy()
    co = ts.Coarse(dev)
    net = ts.ClosureSiN().to(dev)
    net.load_state_dict(torch.load("_closure_sin/closure.pt", map_location=dev))
    cap = lambda T, W: [torch.minimum(w, 1 / (co.eps_inf * k)) for w, k in zip(W, yt.oct_diagonals(T))]
    I = torch.eye(3, device=dev, dtype=torch.float64)
    dE = sin.eps_ref() - co.eps_inf
    err, frac, size = {}, [], []
    with torch.no_grad():
        for v in va:
            r, t = rho[v:v + 1].to(dev).float(), truth[v:v + 1].to(dev)

            def ev(k, T, W):
                err.setdefault(k, []).append(mt.rel_error(co.orders(T, list(W)), t, mask)[0].cpu().numpy())
            T0, W0 = co.classical(r)
            TL, WL = ts.apply_closure(net, r, T0, W0, co.eps_inf)
            ev("classical", T0, W0)
            ev("cnn", TL, WL)
            b, shp = so.blocks(so.cells(r[0], 1.0 + cm.EPS_SIO2))
            m = ((b.amax(1) - b.amin(1)) > 1e-6).float().reshape(shp)
            # a face between two uniform blocks of different material is an interface too: flag by the 2-block range
            bm = b.mean(1).reshape(shp)
            near = torch.zeros_like(m)
            for ax in range(3):
                j = ((torch.roll(bm, -1, ax) - bm).abs() > 1e-6).float()
                near = torch.maximum(near, torch.maximum(j, torch.roll(j, 1, ax)))
            lev = [m, torch.maximum(m, near)]
            for _ in range(2):
                x = torch.nn.functional.pad(lev[-1][None, None], (1, 1, 1, 1, 0, 0), mode="circular")
                lev.append(torch.nn.functional.max_pool3d(x, 3, 1, (1, 0, 0))[0, 0])
            maps = [so.octant_map(T0, l[..., None, None].double() * I) for l in lev]               # cumulative: within
            inside = so.octant_map(T0, torch.ones_like(m)[..., None, None].double() * I)
            ring = [maps[0]] + [maps[i] - maps[i - 1] for i in range(1, 4)] + [inside - maps[3]]
            frac.append([float(x.sum() / inside.sum()) for x in ring])
            d2 = (TL - T0) ** 2
            size.append([float((d2 * x).sum() / x.sum().clamp_min(1)) ** 0.5 for x in ring])
            for i, M in enumerate(maps):
                E = [(e > 0).float() for e in yt.oct_diagonals(M)]                                # edges with such an octant
                Tn = T0 + (TL - T0) * M
                ev(f"within {i}", Tn, cap(Tn, [x + (y - x) * e for x, y, e in zip(W0, WL, E)]))
                Tn = T0 + (TL - T0) * (1 - M)
                ev(f"beyond {i}", Tn, cap(Tn, [x + (y - x) * (1 - e) for x, y, e in zip(W0, WL, E)]))
            print(int(seed[v]), meta[v]["family"], {k: round(100 * float(x[-1].mean()), 1) for k, x in err.items()}, flush=True)
        # bulk: what the network does deep inside solid SiN and in an empty (silica) stack
        for name, val in (("SiN", 1.0), ("silica", 0.0)):
            r = torch.full_like(rho[:1], val).to(dev).float()
            T0, W0 = co.classical(r)
            TL, WL = ts.apply_closure(net, r, T0, W0, co.eps_inf)
            k = 50
            eps = lambda T, W: [1 / float(d[0, k].mean()) + float(w[0, k].mean()) * dE for d, w in zip(yt.oct_diagonals(T), W)]
            print(name, "bulk eps(540 nm) x, y, z: classical", np.round(eps(T0, W0), 4), "network", np.round(eps(TL, WL), 4),
                  "| eps_inf", np.round([1 / float(d[0, k].mean()) for d in yt.oct_diagonals(TL)], 4), "W", np.round([float(w[0, k].mean()) for w in WL], 4))
    print("classes", CLASSES)
    print("fraction of octants", np.round(np.mean(frac, 0), 3))
    print("rms correction per class", np.round(np.mean(size, 0), 4))
    for k, x in err.items():
        print(f"{k:10s} {100 * np.mean(x):5.1f}")
    np.savez(a.out, frac=frac, size=size, seed=seed[va], **{k.replace(" ", "_"): np.array(x) for k, x in err.items()})
