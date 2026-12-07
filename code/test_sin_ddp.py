"""Data-parallel decomposition of the SiN training step (train_sin.step_loss): the gradient of the global batch on one
process must equal the mean over G ranks of the gradients of their slices, with the equivariance sums taken over the
global batch (the all-reduce is replaced by the precomputed sum). Run on a non-zero closure (a few random weights in the
head), with mirrored samples and every D4 element of the penalty. usage: python test_sin_ddp.py DATA_DIR [G]"""
import os
import sys

os.environ.setdefault("LH_LAMBDAS_NM", "420,450,470,510,540,570,600,635,670")
import torch  # noqa: E402

import train_sin as ts  # noqa: E402

G = int(sys.argv[2]) if len(sys.argv) > 2 else 2
dev = "cuda"
rho, truth, *_ = ts.load(sys.argv[1])
mask = ts.mt.crop_orders(torch.tensor(ts.mt.propagating_mask(ts.cm.PERIOD_NM // ts.DX, ts.cm.LAMBDAS_NM)),
                         2 * ts.KEEP + 1).numpy()
co = ts.Coarse(dev)
torch.manual_seed(0)
net = ts.ClosureSiN(16, 2).to(dev)
with torch.no_grad():
    for p in net.head.parameters():
        p.normal_(0, 1e-2)
params = list(net.parameters())
pairs = [ts.tc.mirror(rho[i:i + 1], truth[i:i + 1], fx, fy) for i, fx, fy in ((0, False, True), (1, True, True))][:G]
r, t = torch.cat([p[0] for p in pairs]).to(dev).float(), torch.cat([p[1] for p in pairs]).to(dev)
worst = 0.0
for g in ts.D4[1:]:
    net.zero_grad()
    loss, lo, le = ts.step_loss(co, net, r, t, g, mask, 0.1, 1, lambda x: x)
    loss.backward()
    full = torch.cat([p.grad.reshape(-1) for p in params]).clone()
    with torch.no_grad():                                                       # what the all-reduce returns
        nd = 0
        for k in range(G):
            T, W = co.classical(r[k:k + 1])
            nd = nd + torch.stack(ts.equivariance_gap(co, net, r[k:k + 1], g, T, W))
    acc, los = 0, []
    for k in range(G):
        net.zero_grad()
        lk, lok, lek = ts.step_loss(co, net, r[k:k + 1], t[k:k + 1], g, mask, 0.1, G, lambda x: nd)
        lk.backward()
        acc = acc + torch.cat([p.grad.reshape(-1) for p in params]) / G
        los.append(float(lok))
    e = float((acc - full).abs().max() / full.abs().max())
    worst = max(worst, e)
    print(f"g {g}: |grad_ranks - grad_full| / max|grad| {e:.1e}, loss {float(lo):.6f} vs mean of slices "
          f"{sum(los) / G:.6f}, gap {float(le):.4f} vs {float(lek):.4f}")
print("PASS" if worst < 1e-4 else "FAIL", f"worst {worst:.1e}")
