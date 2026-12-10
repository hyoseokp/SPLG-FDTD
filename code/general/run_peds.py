"""All PEDS runs, several at a time on one GPU: for each solver a sweep of the start weight and the learning rate (600 iterations), the
setting with the smallest error on unseen structures (never the unseen indices or silicon), then the final runs. Finished runs are skipped.
usage: python run_peds.py DATA_DIR OUT_DIR [WORKERS]"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

data, out = sys.argv[1], Path(sys.argv[2])
pool = ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 1)


def run(name, *args):
    f = out / name / "history.json"
    iters = int(args[args.index("--iters") + 1])
    if not (f.exists() and json.load(open(f))["hist"][-1]["it"] == iters):
        print("==", name, *args, flush=True)
        (out / name).mkdir(parents=True, exist_ok=True)
        with open(out / name / "log.txt", "w") as log:
            subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("peds.py")), data, str(out / name), *args], check=True, stdout=log, stderr=log)
    h = json.load(open(f))["hist"][-1]
    print("finished", name, h, flush=True)
    return h


sweep = {s: {(w0, lr): pool.submit(run, f"sweep_{s}_w{w0}_lr{lr}", "--solver", s, "--w0", w0, "--lr", lr, "--iters", "600", "--every", "200")
             for w0 in ("0.05", "0.5") for lr in ("1e-3", "3e-4")} for s in ("corrected", "yee")}


def best(s):
    res = {k: f.result()["train"] for k, f in sweep[s].items()}
    b = min(res, key=res.get)
    print("sweep", s, {" ".join(k): round(v, 4) for k, v in res.items()}, "->", b, flush=True)
    return "--solver", s, "--w0", b[0], "--lr", b[1]


o = best("corrected")
jobs = [pool.submit(run, "corrected_0", *o, "--iters", "4000")]
jobs += [pool.submit(run, f"corrected_{k}", *o, "--iters", "4000", "--seed", k) for k in ("1", "2")]
jobs += [pool.submit(run, f"corrected_n{n}", *o, "--iters", "1500", "--limit", n) for n in ("16", "60", "168")]
jobs += [pool.submit(run, "yee_0", *best("yee"), "--iters", "4000")]
for j in jobs:
    j.result()
print("ALL DONE", flush=True)
