"""Strip decomposition of the coarse solver over several GPUs (single domain, no tiling).

The periodic domain is cut along y into strips of NYl rows; every strip lives on one GPU with GH = 2 ghost rows on
each side (the y radius of the K0 / N0 / M stencils), local planes (B, planes, NY = NYl + 2 GH, N). The kernels of
cuda_yee run unchanged on the local planes (their y wrap only touches ghost rows, whose values are garbage until
refreshed). RevRun's forward and backward passes are generators that pause after every kernel whose output is read
at y-neighbours; at each pause the ghost rows of those arrays are refreshed from the neighbouring strips (a ring,
periodic in y). Every interior row therefore sees exactly the operands of the single-domain run, and the outputs
and gradients on interior rows are those of the single domain (up to the summation order of the stencil fast path
near y = 0 of the global grid).

Exchanges per step: forward g, E, JS, c, H; backward (reconstruction and adjoint) cb, t, Ebar, c, H, JS, g, E, gbar,
Hbar. Static inputs (S, OD, W) are formed by the caller with their ghost rows (ghosted()).

Communicators: LocalComm drives all strips from one process (one GPU or one per strip; peer copies) and is used to
validate the decomposition; NcclComm runs one strip per process (torchrun), exchanging the ghost rows with NCCL
point-to-point operations (NVLink within a node, InfiniBand across nodes)."""
from __future__ import annotations

import torch

import cuda_yee as cu


def _adjoint(cy):
    if isinstance(cy,cu.CudaYee):
        return cu
    from torchfdtd.hodge.cuda import adjoint as backend
    return backend

GH = 2


def strip_rows(N, nstrips, s):
    """Global rows [r0, r1) of strip s (N divisible by nstrips)."""
    assert N % nstrips == 0, "the grid rows must split evenly into strips"
    n = N // nstrips
    return s * n, (s + 1) * n


def ghosted(t, r0, r1, gh=GH):
    """Rows r0 - gh .. r1 + gh (periodic) of a global (..., N, N) tensor; differentiable."""
    N = t.shape[-2]
    idx = torch.arange(r0 - gh, r1 + gh, device=t.device) % N
    return t.index_select(-2, idx)


def interior(t, gh=GH):
    """The interior rows of a local (..., NY, N) tensor."""
    return t[..., gh:t.shape[-2] - gh, :]


class LocalComm:
    """All strips in this process (one device, or one device per strip). drive() advances the strips' generators in
    lockstep and refreshes the ghost rows at every pause."""

    def drive(self, gens):
        while True:
            items = [next(g, None) for g in gens]
            if items[0] is None:
                assert all(it is None for it in items)
                return
            assert len({it[0] for it in items}) == 1, "strips out of step"
            self.exchange([it[1] for it in items])

    @staticmethod
    def exchange(arrays):
        """arrays[s]: the tuple of local arrays (..., NY, N) of strip s; ghost rows from the ring neighbours."""
        ns = len(arrays)
        for c in range(len(arrays[0])):
            for s in range(ns):
                dst, up, dn = arrays[s][c], arrays[(s - 1) % ns][c], arrays[(s + 1) % ns][c]
                NYl, NYu = dst.shape[-2] - 2 * GH, up.shape[-2] - 2 * GH          # strips may differ in rows
                dst[..., :GH, :].copy_(up[..., NYu:NYu + GH, :])
                dst[..., GH + NYl:, :].copy_(dn[..., GH:2 * GH, :])


class NcclComm:
    """One strip per process (torch.distributed with the NCCL backend, ranks in strip order). The ghost rows of all
    arrays of one pause travel in one message per direction (packed, batched point-to-point operations)."""

    def __init__(self):
        import torch.distributed as dist
        self.dist = dist
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.up, self.dn = (self.rank - 1) % self.world, (self.rank + 1) % self.world

    def drive(self, gens):
        (gen,) = gens
        for _, arrs in gen:
            self.exchange([arrs])

    def exchange(self, arrays):
        (arrs,) = arrays
        if self.world == 1:
            LocalComm.exchange([arrs])
            return
        NYl = arrs[0].shape[-2] - 2 * GH
        to_up = torch.cat([a[..., GH:2 * GH, :].reshape(-1) for a in arrs])          # my first interior rows
        to_dn = torch.cat([a[..., NYl:NYl + GH, :].reshape(-1) for a in arrs])       # my last interior rows
        from_up, from_dn = torch.empty_like(to_dn), torch.empty_like(to_up)
        P2P = self.dist.P2POp
        ops = [P2P(self.dist.isend, to_up, self.up), P2P(self.dist.irecv, from_dn, self.dn),
               P2P(self.dist.isend, to_dn, self.dn), P2P(self.dist.irecv, from_up, self.up)]
        for r in self.dist.batch_isend_irecv(ops):
            r.wait()
        o = 0
        for a in arrs:
            m = a[..., :GH, :].numel()
            a[..., :GH, :].copy_(from_up[o:o + m].view(a[..., :GH, :].shape))
            a[..., GH + NYl:, :].copy_(from_dn[o:o + m].view(a[..., GH + NYl:, :].shape))
            o += m


class _RunStrips(torch.autograd.Function):
    """Exit-plane DFT of every strip (interior rows) from the strips' solver inputs; reverse-reconstruction
    adjoint. Inputs per strip: Sx, Sy, Sz, OD, Wx, Wy, Wz with ghost rows (OD, W may be None)."""

    @staticmethod
    def forward(ctx, comm, cys, pol, interval, trace, segments, *flat):
        k = len(flat) // len(cys)
        need = any(ctx.needs_input_grad[6:])
        runs = []
        for s, cy in enumerate(cys):
            Sx, Sy, Sz, OD, Wx, Wy, Wz = flat[s * k:(s + 1) * k]
            W = None if Wx is None else (Wx.contiguous(), Wy.contiguous(), Wz.contiguous())
            runs.append(_adjoint(cy).RevRun(cy, (Sx.contiguous(), Sy.contiguous(), Sz.contiguous()), None,
                                  None if OD is None else OD.contiguous(), W, pol, interval, trace, need, segments))
        comm.drive([r.forward() for r in runs])
        ctx.comm, ctx.runs, ctx.k = comm, runs, k
        return tuple(interior(r.acc).contiguous() for r in runs)

    @staticmethod
    def backward(ctx, *G):
        runs, ctx.runs = ctx.runs, None
        full = []
        for r, g in zip(runs, G):
            gf = torch.zeros_like(r.acc)
            interior(gf).copy_(g)
            full.append(gf)
        ctx.comm.drive([r.backward(g) for r, g in zip(runs, full)])
        out = []
        for r in runs:
            dSx, dSy, dSz, _, dOD, dWx, dWy, dWz = r.grads
            for d in (dSx, dSy, dSz, dOD, dWx, dWy, dWz):        # the owner strip carries every interior-row term
                if d is not None:
                    d[..., :GH, :].zero_()
                    d[..., d.shape[-2] - GH:, :].zero_()
                out.append(d)
        return (None, None, None, None, None, None, *out)


def make_strips(make_cy, N, nstrips, devices=None):
    """One CudaYee per strip (make_cy(device) builds the coarse solver of the whole problem), local rows NYl + 2 GH."""
    cys = []
    for s in range(nstrips):
        dev = devices[s % len(devices)] if devices else "cuda"
        cy = make_cy(dev)
        r0, r1 = strip_rows(N, nstrips, s)
        cy.ny = r1 - r0 + 2 * GH
        cys.append(cy)
    return cys


def run_strips(comm, cys, inputs, pol="x", reverse="auto", trace="auto", active=None, segments=1):
    """Exit-plane DFT (B, F, 2, NYl, N) complex of every strip. inputs[s] = (Sx, Sy, Sz, OD, (Wx, Wy, Wz)) of strip s
    with ghost rows; active and segments as in cuda_yee.run."""
    if cys and not isinstance(cys[0], cu.CudaYee):
        from torchfdtd.hodge import strips
        if isinstance(comm, LocalComm):
            comm = strips.LocalComm()
        elif isinstance(comm, NcclComm):
            comm = strips.NcclComm()
        return strips.run_strips(comm, cys, inputs, pol, reverse, trace, active, segments)
    for cy in cys:
        cy.active = None if active is None else (max(int(active[0]), 0), min(int(active[1]), cy.g.nz))
    interval = _adjoint(cys[0]).interior_interval(cys[0]) if reverse == "auto" else tuple(reverse)
    flat = []
    for Sx, Sy, Sz, OD, W in inputs:
        flat += [Sx, Sy, Sz, OD, *(W if W is not None else (None, None, None))]
    accs = _RunStrips.apply(comm, cys, pol, interval, trace, segments, *flat)
    return [torch.complex(a[:, :, 0], a[:, :, 1]) for a in accs]


# ---------------- preprocessing of a strip (classical tensors, closure, plane inputs) ----------------
HC = 10          # coarse halo rows of the preprocessing: CNN receptive field 5, octant means 1, plane inputs 1, filters


def strip_voxels(rho, r0, r1, hc=HC):
    """Voxel rows 3 (r0 - hc) .. 3 (r1 + hc) (periodic) of global voxels rho (B, Z, n, n); differentiable."""
    n = rho.shape[-2]
    return rho.index_select(-2, torch.arange(3 * (r0 - hc), 3 * (r1 + hc), device=rho.device) % n)


def strip_inputs(co, net, rho_ext, hc=HC, tt=None):
    """Solver inputs of a strip with its ghost rows, (Sx, Sy, Sz, OD, Wx, Wy, Wz), from its voxel rows extended
    by hc coarse rows on each side: the preprocessing runs on the extended rows and is cropped to the strip +- GH,
    where it equals the preprocessing of the whole domain. co: an object with classical() and eps_inf; tt: the
    training module of the material (solver_inputs; default train_tio2)."""
    Sx, Sy, Sz, OD, *W = _flat_inputs(co, net, rho_ext, tt)
    crop = lambda t: t[..., hc - GH:t.shape[-2] - hc + GH, :]
    return (crop(Sx), crop(Sy), crop(Sz), crop(OD), *[crop(w) for w in W])


class _HaloRows(torch.autograd.Function):
    """NCCL: the local rows (..., ny, n) extended by h rows of each ring neighbour; the backward pass returns the
    halo gradients to their owners and adds them there."""

    @staticmethod
    def forward(ctx, x, comm, h):
        ctx.comm, ctx.h = comm, h
        x = x.contiguous()
        top, bot = _swap(comm, x[..., -h:, :].contiguous(), x[..., :h, :].contiguous())
        return torch.cat([top, x, bot], -2)

    @staticmethod
    def backward(ctx, g):
        h = ctx.h
        g = g.contiguous()
        from_up, from_dn = _swap(ctx.comm, g[..., -h:, :].contiguous(), g[..., :h, :].contiguous())
        gx = g[..., h:-h, :].clone()
        gx[..., :h, :] += from_up                       # my first rows were the bottom halo of the rank above
        gx[..., -h:, :] += from_dn                      # my last rows were the top halo of the rank below
        return gx, None, None


def _swap(comm, to_dn, to_up):
    """Send to_dn to the rank below and to_up to the rank above; returns (from the rank above, from the rank below)."""
    dist = comm.dist
    from_up, from_dn = torch.empty_like(to_dn), torch.empty_like(to_up)
    P2P = dist.P2POp
    ops = [P2P(dist.isend, to_dn, comm.dn), P2P(dist.irecv, from_up, comm.up),
           P2P(dist.isend, to_up, comm.up), P2P(dist.irecv, from_dn, comm.dn)]
    for r in dist.batch_isend_irecv(ops):
        r.wait()
    return from_up, from_dn


def halo_rows(x, comm, h):
    """x (..., ny, n) of this rank extended by h rows of each neighbour (one rank: periodic wrap)."""
    if comm.world == 1:
        return torch.cat([x[..., -h:, :], x, x[..., :h, :]], -2)
    return _HaloRows.apply(x, comm, h)


def gather_rows(x, comm, root=0):
    """Rows of all ranks concatenated in rank order on root (other ranks: None); not differentiable (see scatter)."""
    dist = comm.dist
    parts = [torch.empty_like(x) for _ in range(comm.world)] if comm.rank == root else None
    dist.gather(x.contiguous(), parts, dst=root)
    return torch.cat(parts, -2) if comm.rank == root else None


def scatter_rows(full, like, comm, root=0):
    """Inverse of gather_rows: root's (..., world * ny, n) split by rows back to the ranks."""
    dist = comm.dist
    out = torch.empty_like(like)
    parts = list(full.chunk(comm.world, -2)) if comm.rank == root else None
    dist.scatter(out, [p.contiguous() for p in parts] if parts else None, src=root)
    return out


def strip_inputs_chunked(co, net, rho_ext, chunk=32, hc=HC, ckpt=True, tt=None):
    """strip_inputs computed in row chunks of `chunk` coarse rows (each with its own hc halo) and concatenated: the
    same values, with the preprocessing (and, with ckpt, its recomputation in the backward pass) held for one chunk
    at a time."""
    from torch.utils.checkpoint import checkpoint
    nyl, m = rho_ext.shape[-2] // 3 - 2 * hc, hc - GH        # m: halo of every chunk (that of the ghost rows)
    parts = []
    for c0 in range(0, nyl, chunk):
        c1 = min(c0 + chunk, nyl)
        lo, hi = c0 - (GH if c0 == 0 else 0), c1 + (GH if c1 == nyl else 0)          # strip rows of this chunk
        sub = rho_ext[..., 3 * (lo + hc - m):3 * (hi + hc + m), :]                    # strip rows lo - m .. hi + m
        f = lambda r, lo=lo, hi=hi: tuple(t[..., m:m + hi - lo, :] for t in _flat_inputs(co, net, r, tt))
        parts.append(checkpoint(f, sub, use_reentrant=False) if ckpt else f(sub))
    return tuple(torch.cat([p[i] for p in parts], -2) for i in range(len(parts[0])))


def _flat_inputs(co, net, rho, tt=None):
    if tt is None:
        import train_tio2 as tt
    return tt.solver_inputs(co, net, rho)


# ---------------- latent rows of a D4 quarter across ranks (design_lens_d4_dist): halo rows with mirror images at
# the quarter edges, distributed transpose
class _MirrorHalo(torch.autograd.Function):
    """x (K, rows, Lq): this rank's latent rows -> rows extended by h rows above (the rank above's last rows, or the
    mirror image about the quarter's centre row on rank 0) and hb rows below (the rank below's first rows, hb = h;
    the mirror image about the cell edge on the last rank); the backward pass returns the halo gradients to their
    owners."""

    @staticmethod
    def forward(ctx, x, comm, h, hb):
        first, last = comm.rank == 0, comm.rank == comm.world - 1
        assert last or hb == h
        ctx.comm, ctx.h, ctx.hb = comm, h, hb
        x = x.contiguous()
        fu, fd = _swap_open(comm, None if first else x[:, :h], None if last else x[:, -h:], (x.shape[0], h, x.shape[2]), x)
        top = x[:, :h].flip(1) if first else fu
        bot = x[:, -hb:].flip(1) if last else fd
        return torch.cat([top, x, bot], 1)

    @staticmethod
    def backward(ctx, g):
        comm, h, hb = ctx.comm, ctx.h, ctx.hb
        first, last = comm.rank == 0, comm.rank == comm.world - 1
        g = g.contiguous()
        gt, gb = g[:, :h], g[:, g.shape[1] - hb:]
        gm = g[:, h:g.shape[1] - hb].clone()
        # to the rank above: my top-halo gradient (its last h rows); to the rank below: my bottom-halo gradient
        fu, fd = _swap_open(comm, None if first else gt, None if last else gb, (g.shape[0], h, g.shape[2]), g)
        if first:
            gm[:, :h] += gt.flip(1)
        else:
            gm[:, :h] += fu                                  # the rank above's bottom halo: my first h rows
        if last:
            gm[:, -hb:] += gb.flip(1)
        else:
            gm[:, -h:] += fd                                 # the rank below's top halo: my last h rows
        return gm, None, None, None


def _swap_open(comm, to_up, to_dn, shape, like):
    """Send to_up to the rank above and to_dn to the rank below (none at the quarter edges); returns (from the rank
    above, from the rank below), each of the given shape."""
    dist = comm.dist
    P2P, ops, fu, fd = dist.P2POp, [], None, None
    if comm.rank > 0:
        fu = torch.empty(shape, dtype=like.dtype, device=like.device)
        ops += [P2P(dist.isend, to_up.contiguous(), comm.rank - 1), P2P(dist.irecv, fu, comm.rank - 1)]
    if comm.rank < comm.world - 1:
        fd = torch.empty(shape, dtype=like.dtype, device=like.device)
        ops += [P2P(dist.isend, to_dn.contiguous(), comm.rank + 1), P2P(dist.irecv, fd, comm.rank + 1)]
    if ops:
        for r in dist.batch_isend_irecv(ops):
            r.wait()
    return fu, fd


def mirror_halo(x, comm, h, hb):
    """x (K, rows, Lq) of this rank extended by h rows above and hb below (neighbours, or mirror images)."""
    if comm.world == 1:
        return torch.cat([x[:, :h].flip(1), x, x[:, -hb:].flip(1)], 1)
    return _MirrorHalo.apply(x, comm, h, hb)


def transpose_rows(x, comm, vrows):
    """Rows of q^T owned by this rank from the rows of q (K, rows, Lq) owned by every rank (vrows: every rank's
    [v0, v1)); point-to-point exchange of the blocks. Not differentiable (the latent and its gradient)."""
    dist = comm.dist
    me = comm.rank
    v0, v1 = vrows[me]
    blocks = [None] * comm.world
    ops = []
    for s, (s0, s1) in enumerate(vrows):
        if s == me:
            blocks[s] = x[:, :, v0:v1]
            continue
        blocks[s] = torch.empty((x.shape[0], s1 - s0, v1 - v0), dtype=x.dtype, device=x.device)
        ops += [dist.P2POp(dist.isend, x[:, :, s0:s1].contiguous(), s), dist.P2POp(dist.irecv, blocks[s], s)]
    if ops:
        for r in dist.batch_isend_irecv(ops):
            r.wait()
    return torch.cat([b.transpose(1, 2) for b in blocks], 2)                      # (K, my rows, Lq)


def symmetric_rows(x, comm, vrows):
    """Rows of the symmetric matrix that keeps the upper triangle (columns >= rows) of the rows x (K, rows, Lq) of
    every rank and mirrors it below the diagonal (the octant latent of a D4 design, as rows of the quarter)."""
    v0, v1 = vrows[comm.rank]
    xt = transpose_rows(x, comm, vrows)
    r, c = torch.arange(v0, v1, device=x.device)[:, None], torch.arange(x.shape[2], device=x.device)[None, :]
    return torch.where(c >= r, x, xt)


def symmetrized_grad_rows(g, comm, vrows):
    """Rows of g + g^T - diag(g) from the rows g (K, rows, Lq) of every rank: the gradient of the octant latent on
    both triangles of the symmetric quarter latent."""
    v0, v1 = vrows[comm.rank]
    gt = transpose_rows(g, comm, vrows)
    r = torch.arange(v0, v1, device=g.device)
    gt[:, r - v0, r] -= g[:, r - v0, r]
    return g + gt
