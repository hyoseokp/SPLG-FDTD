import time
import numpy as np
import torch
import common as cm
import tfd_ref

if __name__ == "__main__":
    rho = cm.random_patterns(1, torch.Generator().manual_seed(3))["rho"]
    refs = {dx: tfd_ref.build(dx) for dx in (20, 10)}
    eps = {dx: tfd_ref.eps_array(refs[dx]["spec"], refs[dx]["n"], maps=tfd_ref.layer_maps(rho, dx)) for dx in refs}
    rec = {}
    for dx in refs:
        tfd_ref.run(refs[dx], eps[dx]) if dx == 20 else None
        t0 = time.time(); rec[dx] = tfd_ref.run(refs[dx], eps[dx])[0]; rec[dx, "t"] = time.time() - t0
    import tfd_fast
    tfd_fast.enable()
    for dx in refs:
        t0 = time.time(); b = tfd_ref.run(refs[dx], eps[dx])[0]; tb = time.time() - t0
        print(f"dx {dx}: recorded {rec[dx, 't']:.1f} s, forward-only {tb:.1f} s, max rel diff {np.abs(rec[dx] - b).max() / np.abs(rec[dx]).max():.2e}", flush=True)
