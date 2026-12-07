"""All lens designs of the study: runs group_delay.py and lens_metrics.py where their outputs are missing or older than
the scripts, and collects one table, paper/figdata/lens_table.json. A fine-grid value is the Richardson combination of the
20 and 10 nm grids where the 10 nm grid fitted in memory, else the corrected 20 nm grid.
usage: python collect_results.py [--no-run]"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
R = HERE.parent / "runs_pod"
PY = sys.executable
CASES = {   # case: {layers: (classical directory candidates, learned directory candidates)}
    "D10, H 3.84": {1: (["reverify_classical2/d10L1"], ["highna_learned/ld10L1"]),
                    4: (["reverify_classical3/d10L4"], ["highna_learned/ld10L4"]),
                    16: (["reverify_classical2/d10L16"], ["highna_learned/ld10L16"])},
    "D10, H 1.92": {1: (["highna_h1920/h19d10L1"], ["highna_learned_h1920b/lh19d10L1"]),
                    4: (["highna_h1920/h19d10L4"], ["highna_learned_h1920/lh19d10L4"]),
                    8: (["highna_h1920/h19d10L8"], ["highna_learned_h1920b/lh19d10L8"]),
                    16: (["highna_h1920_L16/h19d10L16"], ["highna_learned_h1920/lh19d10L16"])},
    "D20, H 3.84": {1: (["reverify_classical_d20/d20L1"], ["highna_learned/ld20L1"]),
                    4: (["reverify_classical_d20/d20L4"], ["highna_learned/ld20L4"]),
                    16: (["reverify_classical_d20/d20L16"], ["highna_learned/ld20L16"])},
    "D25, H 3.84": {4: ([], ["highna_learned_d25b/ld25L4"]), 16: ([], ["highna_learned_d25/ld25L16"])},
    "D30, H 3.84": {1: (["highna_prelim/d30L1"], ["highna_learned/ld30L1"]),
                    4: (["reverify_classical2/d30L4"], []),
                    16: (["reverify_classical3/d30L16"], ["highna_learned/ld30L16"])},
}


def fine(p):
    if (p / "verify.json").exists():
        d = json.load(open(p / "verify.json"))
        return d.get("richardson_20_10", d["yee20"]), d["yee20"], "richardson_20_10" in d, d.get("references", "plain")
    line = open(p / "verify.log").readline()                            # the 10 nm part ran out of memory
    v = json.loads(line.split(":", 1)[1])
    return v, v, False, "corrected"


def fresh(out, *src):
    return out.exists() and all(out.stat().st_mtime > s.stat().st_mtime for s in src)


def analyze(p, dx=20):
    for script, name in (("group_delay.py", f"group_delay_{dx}nm.json"), ("lens_metrics.py", f"lens_metrics_{dx}nm.json")):
        if "--no-run" not in sys.argv and (p / f"exit_quarter_{dx}nm.npz").exists() and not fresh(p / name, HERE / script):
            r = subprocess.run([PY, str(HERE / script), str(p), str(dx)], capture_output=True, text=True)
            print((r.stdout.split("\n")[0] or r.stderr[-300:]), flush=True)


rows = []
for case, by in CASES.items():
    for nl, cand in sorted(by.items()):
        for arm, names in zip(("classical", "learned"), cand):
            for name in names:
                p = R / name
                if not (p / "history.json").exists():
                    continue
                analyze(p)
                h = json.load(open(p / "history.json"))
                vf, v20, rich, refs = fine(p)
                row = dict(case=case, layers=nl, arm=arm, path=name, seed=h["args"].get("seed", 0), D=h["args"]["diam_um"],
                           f=h["args"]["focal_um"], H=h["args"]["H"], model=h["best_binary"]["per_lambda"], fine=vf, yee20=v20,
                           richardson=rich, references=refs, total_sec=h.get("total_sec"), it=h["best_binary"]["it"],
                           sec_per_it=h["history"][-1]["sec"] / len(h["history"]), peak_gib=h["history"][-1]["peak_gib"],
                           binary_history=[(e["it"], e["binary_fom"]) for e in h["history"] if e["binary_fom"] is not None],
                           fom_history=[e["fom"] for e in h["history"]])
                q = p / "group_delay_20nm.json"
                row["gd"] = json.load(open(q)) if q.exists() else None
                q = p / "lens_metrics_20nm.json"
                row["metrics"] = json.load(open(q)) if q.exists() else None
                rows.append(row)
                print(f"{case} L{nl:<2d} {arm:9s} model {np.mean(row['model']):.3f} fine {np.mean(vf):.3f} min {np.min(vf):.3f}", flush=True)
out = HERE.parent / "paper" / "figdata" / "lens_table.json"
json.dump(rows, open(out, "w"), indent=0)
print("wrote", out, len(rows))
