"""Communication logic of the D4 quarter strips on CPU tensors, 1-4 ranks as threads with an in-process stand-in for
torch.distributed's point-to-point API (P2POp, batch_isend_irecv; FIFO per rank pair, as NCCL; the Windows build of
torch has no usable gloo transport), against the single-process equivalents: ghost rows of D4Strips.fill (neighbour
exchange of NcclComm + y mirrors at the quarter edges; the x mirror kernel is replaced by a no-op), latent halo rows
with mirror images (dist_yee.mirror_halo: values and gradients), distributed transpose (dist_yee.transpose_rows).
usage: python test_d4_dist_comm.py"""
import queue
import threading

import torch

import d4_yee as d4
import dist_yee as dy

GH = d4.GH


class FakeDist:
    class P2POp:
        def __init__(self, op, tensor, peer):
            self.op, self.tensor, self.peer = op, tensor, peer

    class _Done:
        def wait(self):
            pass

    isend, irecv = "send", "recv"

    def __init__(self, rank, box):
        self.rank, self.box = rank, box

    def batch_isend_irecv(self, ops):
        for o in ops:
            if o.op == "send":
                self.box[(self.rank, o.peer)].put(o.tensor.detach().clone())
        for o in ops:
            if o.op == "recv":
                o.tensor.copy_(self.box[(o.peer, self.rank)].get(timeout=60))
        return [FakeDist._Done()]


class FakeComm(dy.NcclComm):
    def __init__(self, rank, world, box):
        self.dist, self.rank, self.world = FakeDist(rank, box), rank, world
        self.up, self.dn = (rank - 1) % world, (rank + 1) % world


class _Cy:                                     # stand-in for CudaYee (fill only sets ny / nx and calls _x)
    pass


def ref_rows(full, Nq, spec):
    """The undivided quarter's arrays (rows with ghosts) after the y mirrors at both edges."""
    a = torch.nn.functional.pad(full, (0, 0, GH, GH))
    for t, k in zip(a, d4._kinds(spec, 1, True)):
        d4._ymirror(t, k, GH, "low")
        d4._ymirror(t, k, GH + Nq, "high")
    return a


def worker(rank, world, box, out):
    comm = FakeComm(rank, world, box)
    g = torch.Generator().manual_seed(0)
    Nq, NX = 6 * world + 4, 7
    full = torch.randn(3, 2, 4, Nq + 1, NX, dtype=torch.float64, generator=g)        # three arrays
    oks = []
    for spec in (d4._E, d4._H):
        d4s = d4.D4Strips(comm, [_Cy()], Nq, [rank], world)
        d4s._x = lambda i, arrays, spec_, parity=True: None
        r0, r1 = d4s.rows[0]
        loc = [torch.nn.functional.pad(full[c][..., r0:r1, :], (0, 0, GH, GH)).contiguous() for c in range(3)]
        d4s.fill([tuple(loc)], spec)
        ref = ref_rows(full, Nq, spec)
        oks.append(all(torch.equal(loc[c], ref[c][..., r0:r1 + 2 * GH, :]) for c in range(3)))
    # latent rows with mirror halos: values and gradients
    Lq, K, h = 3 * Nq, 2, 5
    lat = torch.randn(K, Lq, 9, dtype=torch.float64, generator=g)
    rows = [d4.quarter_rows(Nq, world, s) for s in range(world)]
    vrows = [(3 * r0, min(3 * r1, Lq)) for r0, r1 in rows]
    v0, v1 = vrows[rank]
    hb = 3 * rows[rank][1] + h - v1
    x = lat[:, v0:v1].clone().requires_grad_(True)
    ext = dy.mirror_halo(x, comm, h, hb)
    refl = lambda v: torch.where(v >= Lq, 2 * Lq - 1 - v, torch.where(v < 0, -v - 1, v))
    idx = lambda s: refl(torch.arange(3 * rows[s][0] - h, 3 * rows[s][1] + h))
    ok_halo = torch.equal(ext.detach(), lat.index_select(1, idx(rank)))
    wg = torch.Generator().manual_seed(1)
    ws = [torch.randn(K, len(idx(s)), 9, dtype=torch.float64, generator=wg) for s in range(world)]
    (ext * ws[rank]).sum().backward()
    fr = lat.clone().requires_grad_(True)
    sum((fr.index_select(1, idx(s)) * ws[s]).sum() for s in range(world)).backward()
    ok_hgrad = torch.allclose(x.grad, fr.grad[:, v0:v1], rtol=0, atol=1e-12)
    M = torch.randn(K, Lq, Lq, dtype=torch.float64, generator=g)
    T = dy.transpose_rows(M[:, v0:v1].contiguous(), comm, vrows)
    ok_tr = torch.equal(T, M.transpose(1, 2)[:, v0:v1])
    # symmetric latent rows and the symmetrized gradient (design_lens_d4_dist on NCCL)
    X = torch.randn(K, Lq, Lq, dtype=torch.float64, generator=g)
    Q = dy.symmetric_rows(X[:, v0:v1].contiguous(), comm, vrows)
    Qref = torch.where(torch.ones(Lq, Lq, dtype=torch.bool).triu()[None], X, X.transpose(1, 2))
    G = torch.randn(K, Lq, Lq, dtype=torch.float64, generator=g)
    Gs = dy.symmetrized_grad_rows(G[:, v0:v1].clone(), comm, vrows)
    Gref = G + G.transpose(1, 2) - torch.diag_embed(torch.diagonal(G, dim1=1, dim2=2))
    ok_sym = torch.equal(Q, Qref[:, v0:v1]) and torch.allclose(Gs, Gref[:, v0:v1], rtol=0, atol=1e-12)
    out[rank] = (all(oks), ok_halo, ok_hgrad, ok_tr and ok_sym)


if __name__ == "__main__":
    for world in (1, 2, 3, 4):
        box = {(i, j): queue.Queue() for i in range(world) for j in range(world)}
        out = {}
        th = [threading.Thread(target=worker, args=(r, world, box, out)) for r in range(world)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        res = [out.get(r, (False,) * 4) for r in range(world)]
        print(f"{world} ranks: fill (exchange + y mirrors) {all(r[0] for r in res)}  mirror halo {all(r[1] for r in res)}"
              f"  halo grad {all(r[2] for r in res)}  transpose + symmetrization {all(r[3] for r in res)}", flush=True)
