"""Communication logic of dist_yee (NcclComm.exchange, halo_rows forward / backward, gather_rows / scatter_rows) on
CPU tensors with the gloo backend, 1-4 processes, against the single-process equivalents. usage: python test_dist_comm.py"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import dist_yee as dy


def worker(rank, world, port, out):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    comm = dy.NcclComm()
    torch.manual_seed(0)
    full = torch.randn(2, 3, 8 * world, 5, dtype=torch.float64)            # global rows
    ny = 8
    mine = full[..., rank * ny:(rank + 1) * ny, :]
    # ghost-row exchange
    loc = torch.zeros(2, 3, ny + 2 * dy.GH, 5, dtype=torch.float64)
    loc[..., dy.GH:dy.GH + ny, :] = mine
    comm.exchange([(loc,)])
    idx = torch.arange(rank * ny - dy.GH, (rank + 1) * ny + dy.GH) % (ny * world)
    ok_x = torch.equal(loc, full.index_select(-2, idx))
    # halo rows with gradient
    x = mine.clone().requires_grad_(True)
    h = 3
    ext = dy.halo_rows(x, comm, h)
    idx = torch.arange(rank * ny - h, (rank + 1) * ny + h) % (ny * world)
    ok_h = torch.equal(ext.detach(), full.index_select(-2, idx))
    wfull = torch.randn(2, 3, (ny + 2 * h) * world, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    w = wfull[..., rank * (ny + 2 * h):(rank + 1) * (ny + 2 * h), :]
    (ext * w).sum().backward()
    # reference gradient: d/dfull of sum over ranks of <w_r, full[idx_r]>
    fr = full.clone().requires_grad_(True)
    tot = 0
    for r in range(world):
        ir = torch.arange(r * ny - h, (r + 1) * ny + h) % (ny * world)
        tot = tot + (fr.index_select(-2, ir) * wfull[..., r * (ny + 2 * h):(r + 1) * (ny + 2 * h), :]).sum()
    tot.backward()
    ok_g = torch.allclose(x.grad, fr.grad[..., rank * ny:(rank + 1) * ny, :], rtol=0, atol=1e-12)
    # gather / scatter
    g = dy.gather_rows(mine, comm)
    ok_ga = torch.equal(g, full) if rank == 0 else g is None
    back = dy.scatter_rows(full * 2 if rank == 0 else None, mine, comm)
    ok_sc = torch.equal(back, 2 * mine)
    out[rank] = (ok_x, ok_h, ok_g, ok_ga, ok_sc)
    dist.destroy_process_group()


if __name__ == "__main__":
    for world in (1, 2, 3, 4):
        out = mp.Manager().dict()
        mp.spawn(worker, args=(world, 29500 + world, out), nprocs=world, join=True)
        res = [out[r] for r in range(world)]
        print(f"{world} ranks: exchange {all(r[0] for r in res)}  halo {all(r[1] for r in res)}  halo grad {all(r[2] for r in res)}"
              f"  gather {all(r[3] for r in res)}  scatter {all(r[4] for r in res)}", flush=True)
