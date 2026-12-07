"""Speed of one training step (forward + exact adjoint) of the 60 nm CUDA solver."""
import sys
import time

import torch

import common as cm
import hodge_build as hb
import train_closure as tc

if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    co = tc.Coarse("cuda")
    rho = torch.rand(B, cm.PERIOD_NM // cm.PIX_NM, cm.PERIOD_NM // cm.PIX_NM, device="cuda")
    T = hb.full_subpixel(rho, 6).requires_grad_(True)
    for rep in range(2):
        torch.cuda.synchronize(); t0 = time.time()
        o = co.orders(T)
        torch.cuda.synchronize(); t1 = time.time()
        o.abs().pow(2).sum().backward()
        torch.cuda.synchronize(); t2 = time.time()
        print(f"B={B} steps={co.grid.steps}: forward {t1 - t0:.2f} s, backward {t2 - t1:.2f} s", flush=True)
