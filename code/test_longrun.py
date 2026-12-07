"""Validation 10: long-time behaviour of the learned scheme in a lossless closed box (no CPML): the field
norm must stay bounded (no growth) over many periods; also prints the power-iteration certificate."""
import json
import sys

import torch

import common as cm
import cuda_yee as cu
import hodge_build as hb
import train_closure as tc
import yee3d_torch as yt

dev = "cuda"

if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    ckpt = sys.argv[2]
    g = yt.Grid(tc.DX, tc.COURANT)
    sim = yt.Simulation(g, dev)
    cy = cu.CudaYee(sim, tc.FIT["k0"], tc.FIT["n0"])
    cy.be.fill_(1.0); cy.ae.zero_(); cy.bh.fill_(1.0); cy.ah.zero_()
    cy.wave[:] = 0.0
    net = tc.load_closure(ckpt, dev)
    rho = cm.random_patterns(4, torch.Generator().manual_seed(11))["rho"].to(dev)
    with torch.no_grad():
        Ts = hb.full_subpixel(rho, 6)
        Tl = tc.corrected_tensors(Ts, net(rho, Ts))
        T = yt.Hodge(Tl).plane_tensors(g)
        lam = sim.lambda_max(T, yt.k_diagonals(T), None, torch.tensor(tc.FIT["k0"], device=dev), torch.tensor(tc.FIT["n0"], device=dev))
    Sx, Sy, Sz, XY = [t.contiguous() for t in cu.plane_inputs(T)[:4]]          # extruded layer: no octant terms
    st = cy.new_state(4)
    gen = torch.Generator(device=dev).manual_seed(1)
    for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        st[k].normal_(generator=gen)
    buf = cy.buffers(4)
    acc = torch.zeros((4, cy.dft.shape[1], 2, 2, g.n, g.n), device=dev)
    norms = []
    for n in range(steps):
        cy.step(st, n % g.steps, (Sx, Sy, Sz), XY, "x", acc, buf)
        if n % 500 == 0:
            norms.append(float(sum((st[k] ** 2).sum() for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"))))
    r = max(norms) / min(norms)
    out = dict(steps=steps, certificate=g.courant ** 2 * lam / 4, norm_max_over_min=r, norms=norms)
    json.dump(out, open("../paper/figdata/longrun.json", "w"), indent=1)
    print(f"certificate dt^2 lambda_max/4 = {out['certificate']:.3f}; {steps} lossless steps: max/min field norm {r:.3f}")
