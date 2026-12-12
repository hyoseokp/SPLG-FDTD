r"""gen-numbers.tex, tab_general.tex, tab_peds.tex and tab_settings.tex from the results of the general model and of PEDS.
Missing results give a red "??".  python make_gen_numbers.py [MODEL_DIR]   (after code/fig3_general.py MODEL_DIR)"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
R = H.parents[1]
G, P = R / "runs_local" / "general", R / "runs" / "peds"
M = Path(sys.argv[1]) if len(sys.argv) > 1 else G / "L0"
N = json.load(open(R / "paper" / "figdata" / "general_numbers.json"))
E = json.load(open(M / "eval.json"))
Q = r"\textcolor{red}{??}"
SETS = ("train", "gap", "si")
last = lambda d: json.load(open(d / "history.json"))["hist"][-1] if (d / "history.json").exists() else None
f1 = lambda v: Q if v is None else f"{v:.1f}"


def rng(runs, k):
    """Value of the first run and the range of all of them."""
    v = [100 * h[k] for h in runs if h]
    if not v:
        return Q
    return f1(v[0]) + (f" ({min(v):.1f}--{max(v):.1f})" if len(v) > 1 else "")


m = N["mean"]
L = [last(G / f"L{i}") for i in range(3)]
L = L if any(L) else [last(G / "m0")]
for s in SETS:
    m[s]["learned"] = 100 * L[0][s]                              # last iteration of the first final run
out = {}
for s, S in zip(SETS, ("Train", "Gap", "Si")):
    for k, K in (("classical", "Classical"), ("learned", "Learned"), ("yee20", "Fine")):
        out[f"g{K}{S}"] = f1(m[s].get(k))
    out[f"gFactor{S}"] = f1(m[s]["classical"] / m[s]["learned"])
assert all(3.5 <= m[s]["classical"] / m[s]["learned"] < 4.5 for s in SETS), "text says fourfold"
assert abs(m["si"]["learned"] / m["si"]["yee20"] - 1) < 0.1, "text says level of the 20 nm grid in silicon"
assert N["bloch"]["below_classical"] == N["bloch"]["n"], "text says all oblique cases"
assert N["guide"]["si_coupler"]["learned"] > N["guide"]["si_coupler"]["classical"], "text says the coupler gets worse"
out["gUpdates"] = f"{N.get('updates_ratio', 27 * 3331 / 1190):.0f}"                       # 27 times the cells, 3,331 and 1,190 steps
out["gLastCount"] = {6: "six"}.get(N["ppw"]["count"][-1], str(N["ppw"]["count"][-1]))
out["gLastCountNum"] = str(N["ppw"]["count"][-1])
out["gBlochN"], out["gBlochBetter"] = str(N["bloch"]["n"]), str(N["bloch"]["below_classical"])
for k, K in (("si_bend", "Bend"), ("si_coupler", "Coupler")):
    for q in ("classical", "learned"):
        out[f"g{K}{q.capitalize()}"] = f1(N["guide"][k][q]) if k in N["guide"] else Q
short = {"Peds": last(P / "corrected_4000"), "PedsMid": last(P / "corrected_n168"), "PedsTrial": last(P / "sweep_corrected_w0.5_lr1e-3"),
         "Short": last(G / "m0")}                                  # PEDS with 4,000, 1,500 and 600 iterations, ours with 1,500
for s, S in zip(SETS, ("Train", "Gap", "Si")):
    for k, h in short.items():
        out[f"g{k}{S}"] = f1(100 * h[s]) if h else Q
for n, w in ((16, "Few"), (60, "Mid")):
    for k in ("learned", "peds"):
        v = N["size"][k]
        out[f"g{k.capitalize()}{w}"] = f1(v.get(str(n)))
out["gTrainMin"] = "80"
mp = N["map"]["window"]
SP = json.load(open(R / "runs" / "sin_per_wavelength_L0.json"))     # SiN stacks, one run per wavelength
pw = {k: [100 * sum(v) / len(v) for v in SP[k]] for k in ("classical", "learned")}
out["gSinPw"], out["gSinPwClassical"] = (f1(sum(pw[k]) / len(pw[k])) for k in ("learned", "classical"))
out["gSinPwBelow"] = str(sum(l < c for l, c in zip(pw["learned"], pw["classical"])))
chk = [100 * c[2] for c in SP["check20"]]
out["gSinPwCheckMin"], out["gSinPwCheckMax"] = f1(min(chk)), f1(max(chk))
out["gIter"], out["gMapLam"] = f"{N['iterations']:,}", f"{N['map']['wavelength']:.0f}"
for k, K in (("classical", "Classical"), ("L0" if "L0" in mp else "m0", "Learned"), ("peds4000" if "peds4000" in mp else "peds1500", "Peds")):
    out[f"gMap{K}"] = f"{mp[k]:.0f}"
assert N["map"]["set"] == "si", "text says silicon"
for s, S in zip(SETS, ("Train", "Gap", "Si")):
    out["gMapLam" + S] = "%.0f" % N["map_" + s]["wavelength"]
out["gPedsBelow"] = str(sum(v["peds"] for v in N["below"].values()))


def table(name, cols, head, body):
    t = ["\\begin{tabular}{" + cols + "}", "\\toprule", head + r"\\", "\\midrule", *[b if b == "\\midrule" else b + r"\\" for b in body], "\\bottomrule", "\\end{tabular}"]
    (H / f"{name}.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


HEAD = " & Unseen structures & Unseen indices & Silicon"
row = lambda lab, v: " & ".join([lab, *v])
nm = lambda t, d: rf"{t} \SI{{{d}}}{{\nano\metre}}"
table("tab_general", "lccc", "Model" + HEAD, [row(nm("Classical", 60), [f1(m[s]["classical"]) for s in SETS]),
                                              row(nm(r"PEDS\cite{lh_pestourie2023}", 60), [rng([short["Peds"]], s) for s in SETS]),
                                              row(nm("Learned", 60), [rng(L, s) for s in SETS]),
                                              row(nm("Dispersion-corrected", 20), [f1(m[s]["yee20"]) for s in SETS])])
var = [100 * last(G / d)["train"] for d in ("a_noframes", "a_novanish", "a_octants")]
out["gVarMin"], out["gVarMax"] = f1(min(var)), f1(max(var))

body = []
for k, lab in (("corrected", "Corrected"), ("yee", "Yee")):
    h = P / f"sweep_{k}_w0.5_lr1e-3" / "history.json"
    b = json.load(open(h)) if h.exists() else None
    body.append(row(f"{lab}, coarse solver alone", [f1(100 * b["base"][s]) if b else Q for s in SETS]))
    for w in ("0.05", "0.5"):
        for lr, t in (("1e-3", "10^{-3}"), ("3e-4", r"3\times10^{-4}")):
            body.append(row(f"{lab}, $w={w}$, rate ${t}$, 600 iterations", [rng([last(P / f"sweep_{k}_w{w}_lr{lr}")], s) for s in SETS]))
    if k == "corrected":
        body.append(row(f"{lab}, $w=0.5$, rate $10^{{-3}}$, 4,000 iterations", [rng([short["Peds"]], s) for s in SETS]))
        for n in (168, 60, 16):
            body.append(row(f"{lab}, $w=0.5$, rate $10^{{-3}}$, 1,500 iterations" + (f", {n} structures" if n < 168 else ""), [rng([last(P / f"corrected_n{n}")], s) for s in SETS]))
        body.append("\\midrule")
table("tab_peds", "lccc", "Solver and run" + HEAD, body)

mean = lambda r, k: 100 * np.array(r[k])[r["valid"]].mean()
KEY = ("classical", "learned", "yee20")
body = [row(f"{r['angle']}$^\\circ$, {r['pol']}, index {r['n_hi']:.2f}", [f1(mean(r, k)) for k in KEY]) for r in E.get("bloch", [])] + ["\\midrule"]
NAME = dict(si_bend="S-bend, silicon", si_coupler="Directional coupler, silicon", si_free0="Random 1, silicon", si_free1="Random 2, silicon",
            tio2_free0="Random 1, index 2.4", tio2_free1="Random 2, index 2.4", sin_free0="Random 1, index 2.0", sin_free1="Random 2, index 2.0")
g = {r["name"]: r for r in E.get("guide", [])}
body += [row(lab, [f1(100 * np.mean(g[k][q]["error"])) if k in g else Q for q in KEY]) for k, lab in NAME.items()] + ["\\midrule"]
rc = E.get("rcwa") or [dict(n=n, deg=d, pol=p) for n in (2.0, 2.4, 3.48) for d in (0, 25) for p in "sp"]
body += [row(f"Grating, index {r['n']}, {r['deg']}$^\\circ$, {r['pol']}", [f1(100 * r[k]) if k in r else Q for k in KEY]) for r in rc]
out["gRcwaBelow"], out["gRcwaN"] = str(sum(r["learned"] < r["classical"] for r in rc if "learned" in r)), str(len(rc))
table("tab_settings", "lccc", r"Case & Classical \SI{60}{\nano\metre} & Learned \SI{60}{\nano\metre} & \SI{20}{\nano\metre}", body)
(H / "gen-numbers.tex").write_text("% written by make_gen_numbers.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
                                   + (H / "gen-text.tex").read_text(encoding="utf-8"), encoding="utf-8")
print("missing:", [k for k, v in out.items() if v == Q])
