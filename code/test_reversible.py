"""Validation 9: time reversibility of the learned scheme in a lossless closed box (periodic x, y; PEC z; no
CPML). Run N steps forward from a random state, then N steps backward (H += dt N0 C E, then E -= dt K C^T H),
and report the distance to the initial state; also the discrete energy drift of the forward run."""
import json
import sys

import numpy as np
import torch

import common as cm
import cuda_yee as cu
import hodge_build as hb
import train_closure as tc
import yee3d_torch as yt

dev = "cuda"

if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 595
    ckpt = sys.argv[2] if len(sys.argv) > 2 else None
    g = yt.Grid(tc.DX, tc.COURANT)
    sim = yt.Simulation(g, dev)
    cy = cu.CudaYee(sim, tc.FIT["k0"], tc.FIT["n0"])
    cy.be.fill_(1.0); cy.ae.zero_(); cy.bh.fill_(1.0); cy.ah.zero_()          # lossless: CPML off
    rho = cm.random_patterns(2, torch.Generator().manual_seed(7))["rho"].to(dev)
    Ts = hb.full_subpixel(rho, 6)
    if ckpt:
        net = tc.load_closure(ckpt, dev)
        with torch.no_grad():
            Ts = tc.corrected_tensors(Ts, net(rho, Ts))
    T = yt.Hodge(Ts).plane_tensors(g)
    Sx, Sy, Sz, XY = [t.contiguous() for t in cu.plane_inputs(T)[:4]]          # extruded layer: no octant terms
    S = (Sx, Sy, Sz)
    B, P, N = 2, g.nz + 1, g.n
    st = cy.new_state(B)
    gen = torch.Generator(device=dev).manual_seed(0)
    for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        st[k].normal_(generator=gen)
    st["Ex"][:, 0] = 0; st["Ex"][:, -1] = 0; st["Ey"][:, 0] = 0; st["Ey"][:, -1] = 0
    x0 = {k: v.clone() for k, v in st.items()}
    buf = cy.buffers(B)
    acc = torch.zeros((B, cy.dft.shape[1], 2, 2, N, N), device=dev)
    cy.wave[:] = 0.0
    dt = float(g.courant)
    for n in range(steps):
        cy.step(st, n, S, XY, "x", acc, buf)
    # backward: undo H update (f3 recomputes c from the current E; f4 with -dt adds), then undo E update
    for n in range(steps):
        cx, cy_, cz = buf["c"]
        cy._launch("f3", B, P, N, st["Ex"], st["Ey"], st["Ez"], st["Phx"], st["Phy"], cy.bh, cy.ah, cx, cy_, cz)
        cy._launch("f4", B, P, N, -dt, st["Hx"], st["Hy"], st["Hz"], cx, cy_, cz, cy.wn, 0, cx, cy_, cz)
        cy.e_half(st, 0, S, XY, None, None, buf["g"], -dt, 0.0, -1, acc, "x")
    num = sum(float((st[k] - x0[k]).norm() ** 2) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"))
    den = sum(float(x0[k].norm() ** 2) for k in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"))
    rel = (num / den) ** 0.5
    print(f"{steps} steps forward + backward, float32: relative distance to the initial state {rel:.2e}")
    json.dump(dict(steps=steps, closure=ckpt, rel=rel), open("../paper/figdata/reversibility.json", "w"))
