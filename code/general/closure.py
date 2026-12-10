"""Correction network for any lossless non-dispersive dielectric: corrections of the octant tensors from the permittivity
itself (log eps on 20 nm voxels and the classical tensors).

- The correction of a node is net(neighbourhood) - net(homogeneous medium of the node's mean log eps), the second term
  being the same network with every convolution summed over its kernel: it vanishes identically in homogeneous media.
- SPD and vacuum cap: Cholesky correction of prep_cuda.corrected.
- Frames: the volume can be turned by any of the 48 elements of O_h before the network and the corrected tensors turned
  back (random frame in training: the correction learns the symmetry of the cubic grid at no extra solver run)."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import prep_cuda

PAIR = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (0, 2): 4, (1, 2): 5}
FRAMES = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((0, 1), repeat=3)]
ID = FRAMES[0]


def turn_vox(v, fr):
    """(B, z, y, x) -> flip the axes with s = 1 (s, p in x, y, z order), then new axis a = old axis p[a]."""
    p, s = fr
    ax = lambda a: 3 - a                                   # tensor dim of axis a
    v = v.flip([ax(a) for a in range(3) if s[a]]) if any(s) else v
    return v.permute(0, ax(p[2]), ax(p[1]), ax(p[0]))


def turn_T(T, fr, inverse=False):
    """Octant tensors (B, z, 8, 6, y, x) in the same convention; inverse undoes it."""
    p, s = fr
    T = T.permute(0, 2, 3, 1, 4, 5)                        # (B, 8, 6, z, y, x)
    d = lambda a: 5 - a
    ent = lambda a, b: PAIR[(min(a, b), max(a, b))]
    pairs = list(PAIR)
    q = [p.index(a) for a in range(3)]                     # inverse permutation

    def flip(T):
        if not any(s):
            return T
        T = T.flip([d(a) for a in range(3) if s[a]])[:, [o ^ (s[0] + 2 * s[1] + 4 * s[2]) for o in range(8)]]
        return T * T.new_tensor([(-1.0) ** (s[a] + s[b]) if a != b else 1.0 for a, b in pairs]).view(1, 1, 6, 1, 1, 1)

    def perm(T, p):
        oc = [sum(((o >> a) & 1) << p[a] for a in range(3)) for o in range(8)]
        return T[:, oc][:, :, [ent(p[a], p[b]) for a, b in pairs]].permute(0, 1, 2, d(p[2]), d(p[1]), d(p[0]))
    T = flip(perm(T, q)) if inverse else perm(flip(T), p)
    return T.permute(0, 3, 1, 2, 4, 5).contiguous()


class Closure(nn.Module):
    def __init__(self, width=64, depth=4, vanish=True):
        super().__init__()
        self.depth, self.vanish = depth, vanish                 # vanish=False: ablation without the homogeneous branch
        self.inp = nn.Conv3d(64 + 48, width, 1)
        self.body = nn.ModuleList([nn.Conv3d(width, width, 3) for _ in range(depth)])
        self.head = nn.Conv3d(width, 48, 1, bias=False)
        nn.init.zeros_(self.head.weight)

    def _layer(self, conv, h):
        return F.gelu(conv(h)) + h[..., 1:-1, 1:-1, 1:-1]

    def net(self, le, T):
        """le (B, 3 (n - 1) + 4 per axis) log eps, T (B, z, 8, 6, y, x) on n nodes per axis -> corrections on n - 2 depth."""
        w, D = self.inp.weight, self.depth
        B, sh = T.shape[0], (T.shape[1], T.shape[4], T.shape[5])
        h = F.conv3d(le[:, None], w[:, :64].reshape(-1, 1, 4, 4, 4), stride=3)
        h = F.gelu(h + F.conv3d(T.permute(0, 2, 3, 1, 4, 5).reshape(B, 48, *sh), w[:, 64:], self.inp.bias))
        ck = torch.is_grad_enabled() and h.numel() > 2 ** 27
        for c in self.body:
            h = checkpoint(self._layer, c, h, use_reentrant=False) if ck else self._layer(c, h)
        if not self.vanish:
            d = self.head(h)
            return d.reshape(B, 8, 6, *d.shape[2:]).permute(0, 3, 1, 2, 4, 5)
        c = slice(3 * D, -3 * D)
        m = F.avg_pool3d(le[:, None, c, c, c], 4, 3)               # mean log eps of the node's window
        iso = torch.tensor([1., 1, 1, 0, 0, 0], device=le.device, dtype=le.dtype).repeat(8)
        g = w[:, :64].flatten(1).sum(1)[None, :, None, None, None] * m + (w[:, 64:].flatten(1) @ iso)[None, :, None, None, None] * torch.exp(-m)
        g = F.gelu(g + self.inp.bias[None, :, None, None, None])
        for v in self.body:
            g = F.gelu(F.conv3d(g, v.weight.sum((2, 3, 4), keepdim=True), v.bias)) + g
        d = self.head(h - g)
        return d.reshape(B, 8, 6, *d.shape[2:]).permute(0, 3, 1, 2, 4, 5)

    def forward(self, eps, T, frame=ID):
        """Corrected tensors of the whole grid. eps (B, 3 (P - 1), 3 NY, 3 N) voxels, T (B, P, 8, 6, NY, N) classical."""
        D = self.depth
        le = F.pad(torch.log(eps)[:, None], (3 * D + 2, 3 * D - 1) * 2 + (0, 0), mode="circular")
        le = F.pad(le, (0, 0, 0, 0, 3 * D + 2, 3 * D + 2), mode="replicate")[:, 0]
        B, P, _, _, NY, N = T.shape
        t = F.pad(T.permute(0, 2, 3, 1, 4, 5).reshape(B, 48, P, NY, N), (D, D, D, D, 0, 0), mode="circular")
        iso = F.pad(t, (0, 0, 0, 0, D, D), mode="replicate")
        t = iso.reshape(B, 8, 6, P + 2 * D, NY + 2 * D, N + 2 * D).permute(0, 3, 1, 2, 4, 5)
        d = self.net(turn_vox(le, frame).contiguous(), turn_T(t, frame))
        c = slice(D, -D)
        Tn = prep_cuda.corrected(turn_T(t[:, c][..., c, c], frame), d.contiguous())
        return turn_T(Tn, frame, inverse=True)


def load_net(model):
    """(net or None, stencils) of a training folder or 'classical'."""
    if model == "classical":
        return None, json.load(open(Path(__file__).with_name("k0n0_60_0.42.json")))
    c = torch.load(Path(model) / "last.pt", map_location="cuda")
    net = Closure().cuda()
    net.load_state_dict(c["net"])
    return net.eval().requires_grad_(False), c["stencils"]
