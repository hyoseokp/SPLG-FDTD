"""Depth diagnostics with the free-offset delay metric: group_delay.py on every truncated stack of runs_pod/mech (buildup.py), then a table
paper/figdata/mech_table.json and the LaTeX fragment manuscript/tab_mech.tex. usage: python mech_table.py"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "runs_pod" / "mech"
out = {}
for d in ("ld10L16", "lh19d10L16", "ld20L16"):
    p = M / d
    res = {}
    for npz in sorted(p.glob("exit_quarter_60nm*.npz")):
        suf = npz.stem.replace("exit_quarter_60nm", "")
        subprocess.run([sys.executable, str(Path(__file__).with_name("group_delay.py")), str(p), "60", suf], capture_output=True, text=True)
        g = json.load(open(p / f"group_delay_60nm{suf}.json"))
        res[suf] = dict(rms=g["residual_rms_um"], free=g["in_tolerance_free"], centre=g["in_tolerance_total"])
    out[d] = res
    print(d, {k: (round(v["rms"], 2), round(v["free"], 2)) for k, v in res.items()}, flush=True)
json.dump(out, open(ROOT / "paper" / "figdata" / "mech_table.json", "w"), indent=1)
names = {"ld10L16": r"$D=10$, $H=3.84$", "lh19d10L16": r"$D=10$, $H=1.92$", "ld20L16": r"$D=20$, $H=3.84$"}
ks = (8, 10, 12, 14, 16)
rows = [r"\begin{tabular}{lcccccccccc}", r"\toprule", r"Lens & \multicolumn{5}{c}{Bottom $k$ layers} & \multicolumn{4}{c}{Top $k$ layers} & Upside down\\",
        r"$k$ & " + " & ".join(map(str, ks)) + " & " + " & ".join(map(str, ks[:-1])) + r" & 16\\", r"\midrule"]
for d, lab in names.items():
    r = out[d]
    a = [f"{r[f'_k{k}']['rms']:.2f}" if f"_k{k}" in r else "--" for k in ks]
    b = [f"{r[f'_t{k}']['rms']:.2f}" if f"_t{k}" in r else "--" for k in ks[:-1]]
    rows.append(" & ".join([lab, *a, *b, f"{r['_flip']['rms']:.2f}" if "_flip" in r else "--"]) + r"\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "paper" / "manuscript" / "tab_mech.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
