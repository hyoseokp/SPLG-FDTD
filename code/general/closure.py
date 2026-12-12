"""Compatibility imports and training-directory loader."""
import json
from pathlib import Path

import torch
from splg.general import Closure, ID, FRAMES, PAIR, turn_T, turn_vox

__all__=["Closure","ID","FRAMES","PAIR","turn_T","turn_vox","load_net"]


def load_net(model):
    """(net or None, stencils) of a training folder or 'classical'."""
    if model == "classical":
        return None, json.load(open(Path(__file__).with_name("k0n0_60_0.42.json")))
    c = torch.load(Path(model) / "last.pt", map_location="cpu", weights_only=True)
    net = Closure(vanish=not c.get("args", {}).get("no_vanish", False)).cuda()
    net.load_state_dict(c["net"])
    return net.eval().requires_grad_(False), c["stencils"]
