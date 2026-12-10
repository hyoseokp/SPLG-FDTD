"""LaTeX fragments of the manuscript tables from the measured records: tab_designs, tab_film, tab_window, tab_rings, tab_bench, and the
seed record paper/figdata/seeds.json. usage: python make_tables.py"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "paper" / "manuscript"
T = json.load(open(ROOT / "paper" / "figdata" / "lens_table.json"))
n3 = lambda v: f"{v:.3f}"
n2 = lambda v: f"{v:.2f}"

# ---- all designs
rows = [r"\begin{tabular}{lccccccccccc}", r"\toprule",
        r"$D$, $H$ (\micron) & Layers & Model & $\eta$ & $\eta$ min & Efficiency & Eff.\ min & Width & Shift & Rms (\micron) & In tol. & Req.\\", r"\midrule"]
order = ["D10, H 3.84", "D10, H 1.92", "D20, H 3.84", "D25, H 3.84", "D30, H 3.84"]
for arm in ("learned", "classical"):
    rows.append(r"\multicolumn{12}{l}{" + ("Learned" if arm == "learned" else "Classical") + r" \SI{60}{\nano\metre} model}\\")
    for case in order:
        for r in sorted((x for x in T if x["case"] == case and x["arm"] == arm), key=lambda x: x["layers"]):
            f = np.array(r["fine"])
            tag = "$^{\\mathrm{R}}$" if r["richardson"] else ("$^{\\mathrm{p}}$" if r["references"] != "corrected" else "")
            m, g = r["metrics"], r["gd"]
            head = f"{r['D']:g}, {r['H'] * 1e-3:.2f}"
            if m and g:
                s = m["summary"]
                cols = [n3(s["efficiency_mean"]), n3(s["efficiency_min"]), n2(s["fwhm_over_limit_max"]), n2(s["focal_shift_dof_max"]), n2(g["residual_rms_um"]), n2(g["in_tolerance_free"]), n2(g["required"][-1] / g["bound"])]
            else:
                cols = ["--"] * 7
            rows.append(" & ".join([head, str(r["layers"]), n3(np.mean(r["model"])), n3(f.mean()) + tag, n3(f.min()), *cols]) + r"\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(MS / "tab_designs.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- slab against the transfer matrix
F = json.load(open(ROOT / "tmp" / "sin" / "film_tmm.json"))
lam = F["lambdas"]
R = F["results"]["slab 3840"]
names = (("plain 20 nm", r"Standard \SI{20}{\nano\metre}"), ("plain 10 nm", r"Standard \SI{10}{\nano\metre}"), ("plain Richardson", "Standard, extrapolated"),
         ("corrected 20 nm", r"Corrected \SI{20}{\nano\metre}"), ("corrected 10 nm", r"Corrected \SI{10}{\nano\metre}"), ("corrected Richardson", "Corrected, extrapolated"))
num = lambda v, d: (f"$-${abs(v):.{d}f}" if v < 0 else f"{v:.{d}f}")
rows = [r"\begin{tabular}{l" + "c" * len(lam) + "}", r"\toprule", r"$\lambda$ (nm) & " + " & ".join(f"{v:.0f}" for v in lam) + r"\\", r"\midrule",
        r"\multicolumn{" + str(len(lam) + 1) + r"}{l}{Phase error (degrees)}\\"]
for k, lab in names:
    rows.append(lab + " & " + " & ".join(num(v, 2) for v in R[k]["phase_deg"]) + r"\\")
rows += [r"\midrule", r"\multicolumn{" + str(len(lam) + 1) + r"}{l}{Relative error of the complex transmission (\%)}\\"]
for k, lab in names:
    rows.append(lab + " & " + " & ".join(f"{100 * v:.1f}" for v in R[k]["rel"]) + r"\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(MS / "tab_film.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- time window
rows = [r"\begin{tabular}{lcccc}", r"\toprule", r"Design & Mean, \SI{130}{\femto\second} & Mean, \SI{260}{\femto\second} & Change of the mean & Largest change at one wavelength\\", r"\midrule"]
R_ = ROOT / "runs_pod"
for p in sorted(glob.glob(str(R_ / "highna_h1920*/*/verify_T260.json"))) + sorted(glob.glob(str(R_ / "highna_prelim/*/verify_T260.json"))):
    a = json.load(open(p))
    b = json.load(open(p.replace("verify_T260", "verify")))
    x, y = np.array(b["yee20"]), np.array(a["yee20"])
    h = json.load(open(Path(p).with_name("history.json")))["args"]
    rows.append(f"$D={h['diam_um']:g}$, $H={h['H'] * 1e-3:.2f}$, {h['layers']} layers & {x.mean():.3f} & {y.mean():.3f} & {abs(x.mean() - y.mean()):.4f} & {abs(x - y).max():.4f}" + r"\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(MS / "tab_window.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- outer rings
rows = [r"\begin{tabular}{lcccccc}", r"\toprule", r"Lens & $L_{\max}$ & Ring (\micron) & $L_{\mathrm{del}}$ & $L_{\mathrm{req}}$ & $L_{\mathrm{del}}/L_{\max}$ & In tol.\\", r"\midrule"]
for r in T:
    if r["layers"] == 16 and r["arm"] == "learned" and r["gd"]:
        g = r["gd"]
        for j in range(7, 10):
            d = g["delivered"][j] - g["free_offset_um"]
            rows.append(f"$D={r['D']:g}$, $H={r['H'] * 1e-3:.2f}$ & {g['bound']:.2f} & {g['r'][j]:.2f} & {d:.2f} & {g['required'][j]:.2f} & {d / g['bound']:.2f} & {g['in_tolerance_free_ring'][j]:.2f}" + r"\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(MS / "tab_rings.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- measured layouts
Ls = json.load(open(ROOT / "paper" / "figdata" / "layout_stats.json"))
rows = [r"\begin{tabular}{lccccccc}", r"\toprule", r"$D$, $H$ (\micron) & Layers & Fill & Rings & SiN $<60$ & Silica $<60$ & SiN $<100$ & Silica $<100$\\", r"\midrule"]
for case in order:
    for r in sorted((x for x in Ls if x["case"] == case and x["arm"] == "learned"), key=lambda x: x["layers"]):
        t = next(x for x in T if x["case"] == case and x["layers"] == r["layers"] and x["arm"] == "learned")
        rows.append(f"{t['D']:g}, {t['H'] * 1e-3:.2f} & {r['layers']} & {r['fill']:.2f} & {min(r['fill_by_radius']):.2f}--{max(r['fill_by_radius']):.2f} & "
                    f"{100 * r['sin_below_60']:.1f} & {100 * r['silica_below_60']:.1f} & {100 * r['sin_below_100']:.1f} & {100 * r['silica_below_100']:.1f}" + r"\\")
rows += [r"\bottomrule", r"\end{tabular}"]
(MS / "tab_layout.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- cost
B0 = ROOT / "runs_pod" / "bench_sin"
if (B0 / "out2" / "bench_sin_H3840.json").exists():
    Bn = json.load(open(B0 / "out2" / "bench_sin_H3840.json"))["rows"]
    H = {k: json.load(open(B0 / "out" / f"it_{k}" / "history.json")) for k in ("learned", "classical", "fine")}
    FX = [json.load(open(p)) for p in sorted((B0 / "out").glob("bench_fdtdx_sin_*.json"))]
    ws = [r["L_um"] for r in Bn]
    get = lambda k, g, L: next((f"{r[k]:.3g} ({r[g]:.1f})" for r in Bn if r["L_um"] == L and k in r and g in r), "--")
    rows = [r"\begin{tabular}{l" + "c" * len(ws) + "}", r"\toprule", r"Domain width $L$ (\micron) & " + " & ".join(f"{w:g}" for w in ws) + r"\\", r"\midrule"]
    for lab, k, g in ((r"Learned \SI{60}{\nano\metre}, forward", "learned60_forward_s", "learned60_forward_gib"), (r"Learned \SI{60}{\nano\metre}, gradient", "learned60_gradient_s", "learned60_gradient_gib"),
                      (r"Classical \SI{60}{\nano\metre}, forward", "classical60_forward_s", "classical60_forward_gib"), (r"Classical \SI{60}{\nano\metre}, gradient", "classical60_gradient_s", "classical60_gradient_gib"),
                      (r"Our \SI{20}{\nano\metre}, forward", "yee20_forward_s", "yee20_forward_gib"), (r"Our \SI{20}{\nano\metre}, gradient", "yee20_gradient_s", "yee20_gradient_gib"),
                      (r"TorchFDTD \SI{20}{\nano\metre}, forward", "tfd20_forward_s", "tfd20_peak_gib")):
        rows.append(lab + " & " + " & ".join(get(k, g, L) for L in ws) + r"\\")
    fx = next((d for d in FX if d.get("finite")), None)
    if fx:
        rows.append(r"FDTDX \SI{20}{\nano\metre}, forward & " + " & ".join(f"{fx['best_s']:.3g} ({fx['peak_gib']:.1f})" if abs(w - fx["L_um"]) < 1e-6 else "--" for w in ws) + r"\\")
    rows += [r"\midrule", r"\multicolumn{" + str(len(ws) + 1) + r"}{l}{One design iteration, $D=\SI{10}{\micro\metre}$, $H=\SI{1.92}{\micro\metre}$, 16 layers, quarter cell}\\"]
    for lab, k in ((r"Learned \SI{60}{\nano\metre}", "learned"), (r"Classical \SI{60}{\nano\metre}", "classical"), (r"Direct \SI{20}{\nano\metre}, four record segments", "fine")):
        h = H[k]["history"]
        rows.append(lab + r" & \multicolumn{" + str(len(ws)) + "}{c}{" + f"{h[1]['sec'] - h[0]['sec']:.3g} s ({h[-1]['peak_gib']:.1f} GiB)" + r"}\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (MS / "tab_bench.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# ---- seeds
L = ROOT / "runs_local" / "seeds"
pairs = []
out = dict(pairs=pairs, values=[])
seed0 = {(r["case"], r["layers"], r["arm"]): float(np.mean(r["yee20"])) for r in T}
for case, pat, nl in (("D10, H 1.92", "h19d10L16", 16), ("D20, H 3.84", "d20L16", 16)):
    diffs = []
    for s in (1, 2):
        v = {}
        for arm in ("learned", "classical"):
            p = L / f"{pat}_{arm}_s{s}"
            if (p / "verify.json").exists():
                y = json.load(open(p / "verify.json"))["yee20"]
                h = json.load(open(p / "history.json"))
                v[arm] = float(np.mean(y))
                out["values"].append(dict(case=case, layers=nl, arm=arm, seed=s, yee20=float(np.mean(y)), yee20_min=float(np.min(y)), model=float(np.mean(h["best_binary"]["per_lambda"]))))
        if len(v) == 2:
            diffs.append(v["learned"] - v["classical"])
    if diffs:
        pairs.append(dict(case=case, layers=nl, diff=diffs, seed0=seed0[(case, nl, "learned")] - seed0[(case, nl, "classical")]))
if pairs:
    json.dump(out, open(ROOT / "paper" / "figdata" / "seeds.json", "w"), indent=1)
print("tables written;", len(pairs), "seed groups")
