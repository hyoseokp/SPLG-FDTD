"""Designs of one task with the classical and the learned 60 nm grid from the same random starts, then verification at 20 and 10 nm.
The schedule (240 iterations, beta 4 to 64) was fixed before any design was verified and is the same for both models. Finished steps are skipped.
usage: python run_designs.py TASK MODEL_DIR OUT_DIR SEEDS ITERS WORKERS"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

task, model, out, seeds, iters, workers = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
D = str(Path(__file__).with_name("design.py"))


def call(folder, log, *args):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / log, "w") as f:
        subprocess.run([sys.executable, "-u", D, *args], check=True, stdout=f, stderr=f)


def one(job):
    name, seed = job
    f = out / f"{task}_{name}_{seed}"
    if not (f / "design.json").exists():
        call(f, "design.log", task, "classical" if name == "classical" else model, str(f), "--seed", str(seed), "--iters", iters)
    v = f / "verify.npz"
    if not (v.exists() and "p10" in np.load(v)):
        call(f, "verify.log", "verify", str(f))
    print("finished " + f.name + " " + (f / "verify.log").read_text().strip().replace("\n", " | "), flush=True)


with ThreadPoolExecutor(workers) as ex:
    list(ex.map(one, [(n, s) for s in range(seeds) for n in ("classical", "learned")]))
print("ALL DONE", flush=True)
