"""Trainable SiN corrections. The layout belongs to the model instance."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .silicon_nitride import node_window_volume
from . import ops as prep_cuda


def _body_layer(conv, h):
    p = F.pad(h, (1, 1, 1, 1, 0, 0), mode="circular")
    p = F.pad(p, (0, 0, 0, 0, 1, 1), mode="replicate")
    return F.gelu(conv(p)) + h


class ClosureSiN(nn.Module):
    def __init__(self, width=64, depth=4, *, slab0=18, clad_nm=600):
        super().__init__()
        self.slab0, self.clad_nm = slab0, clad_nm
        self.inp = nn.Conv3d(64 + 48, width, 1)
        self.body = nn.ModuleList([nn.Conv3d(width, width, 3) for _ in range(depth)])
        self.head = nn.Conv3d(width, 48 + 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rho, T):
        return self.core(rho, T[:, self.slab0 - 2 : self.slab0 + rho.shape[1] // 3 + 3])

    def tiled(self, rho, T, rows, halo=8):
        """forward evaluated in strips of rows node rows (y) with a halo of node rows taken periodically, each strip
        recomputed in the backward pass (checkpoint), so that the activations of one strip at a time are held. The
        halo covers the reach of the network (5 node rows), so the result equals forward."""
        NY, Tn = T.shape[-2], T[:, self.slab0 - 2 : self.slab0 + rho.shape[1] // 3 + 3]
        grad = torch.is_grad_enabled() and (rho.requires_grad or Tn.requires_grad)
        three = torch.arange(3, device=rho.device)
        dT, dW = [], []
        for j0 in range(0, NY, rows):
            j1 = min(j0 + rows, NY)
            idx = torch.arange(j0 - halo, j1 + halo, device=rho.device) % NY
            r, t = rho.index_select(2, (3 * idx[:, None] + three).reshape(-1)), Tn.index_select(-2, idx)
            a_, b_ = checkpoint(self.core, r, t, use_reentrant=False) if grad else self.core(r, t)
            dT.append(a_[..., halo : halo + j1 - j0, :])
            dW.append(b_[..., halo : halo + j1 - j0, :])
        return torch.cat(dT, -2), torch.cat(dW, -2)

    def core(self, rho, Tn):
        """Corrections from the voxels rho and the classical tensors Tn of the planes NET0 .. NET0 + NNET - 1."""
        B, NY, N = rho.shape[0], Tn.shape[-2], Tn.shape[-1]
        # first layer on [4x4x4 voxel window of every node, 48 classical entries]: the window part is a stride-3
        # 4x4x4 convolution of the padded voxel volume (same weights, no window or concatenated tensor formed)
        NET0, NNET = self.slab0 - 2, Tn.shape[1]
        OUT0, NOUT = NET0 + 1, NNET - 2
        w = self.inp.weight
        h = F.conv3d(
            node_window_volume(rho, NET0, NNET, self.slab0, self.clad_nm),
            w[:, :64].reshape(-1, 1, 4, 4, 4),
            stride=3,
        )
        h = F.gelu(
            h + F.conv3d(Tn.permute(0, 2, 3, 1, 4, 5).reshape(B, 48, NNET, NY, N), w[:, 64:], self.inp.bias)
        )
        ckpt = torch.is_grad_enabled() and h.requires_grad and h.numel() > 2**26  # large domains: recompute
        for conv in self.body:
            if ckpt:
                h = checkpoint(_body_layer, conv, h, use_reentrant=False)
            else:
                h = _body_layer(conv, h)
        d = self.head(h)[:, :, OUT0 - NET0 : OUT0 - NET0 + NOUT]  # (B, 51, NOUT, NY, N)
        dT = d[:, :48].reshape(B, 8, 6, NOUT, NY, N).permute(0, 3, 1, 2, 4, 5)  # (B, NOUT, 8, 6, NY, N)
        return dT, d[:, 48:]  # (B, 3, NOUT, NY, N)


def apply_closure(net, rho, T, W, eps_inf_t, *, diagonal, tile=0):
    """Corrected octant tensors and pole weights (whole grid)."""
    OUT0, NOUT = net.slab0 - 1, rho.shape[1] // 3 + 3
    dT, dW = net.tiled(rho, T, tile) if tile else net(rho, T)
    Tn = prep_cuda.corrected(T[:, OUT0 : OUT0 + NOUT], dT)
    Tn = torch.cat([T[:, :OUT0], Tn, T[:, OUT0 + NOUT :]], 1)
    kd = diagonal(Tn)
    Wn = []
    for c, (w, k) in enumerate(zip(W, kd)):
        hi = OUT0 + NOUT if c < 2 else OUT0 + NOUT - 1
        wc = w[:, OUT0:hi] * torch.exp(dW[:, c, : hi - OUT0])
        cap = 1.0 / (eps_inf_t * k[:, OUT0:hi])  # coupling of bulk SiN
        wc = wc / torch.clamp(wc / cap, min=1.0)
        Wn.append(torch.cat([w[:, :OUT0], wc, w[:, hi:]], 1))
    return Tn, Wn
