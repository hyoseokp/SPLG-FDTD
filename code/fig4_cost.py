"""Fig. 4 (old panels a, d, e, f) and Supplementary Fig. cost (old b, c): exact gradients and their cost. (a) Reverse reconstruction. (b) Agreement of the fused solver with automatic differentiation and of
reverse reconstruction with the checkpointed adjoint, double precision, SiN operators. (c) Time per cell and step of each solver. (d) Forward
and gradient time against the width of the periodic domain. (e) Time of one design iteration of the 16-layer lens (D = 10 um, H = 1.92 um).
(f) Peak GPU memory of that iteration. One RTX PRO 6000 GPU.
usage: python fig4_cost.py"""
import json

import numpy as np

import figstyle as fs

fs.apply()
V = fs.read_json(fs.FIGDATA / "sin_validation.json")
P = fs.read_json(fs.FIGDATA / "prep_sin.json")
B0 = fs.ROOT / "runs_pod" / "bench_sin"
Bn = fs.read_json(B0 / "out2" / "bench_sin_H3840.json")["rows"]
FX = [fs.read_json(p) for p in sorted((B0 / "out").glob("bench_fdtdx_sin_*.json"))]
H = {k: fs.read_json(B0 / "out" / f"it_{k}" / "history.json") for k in ("learned", "classical", "fine")}
b0 = Bn[0]
fig = fs.figure(95, width_mm=120)                                  # 2 x 2, panels 4:3

# (a) reverse reconstruction
cv = fs.Canvas(fig, 2, 49, 56, 44)
W0, W1 = 5, 50
layers = [(0, 5, fs.PALE["grey"], "CPML"), (5, 13, "#eef3f8", "silica"), (13, 23, "#cfdbea", "SiN stack"), (23, 27, "#eef3f8", "cladding"), (27, 34, "white", "air"), (34, 39, fs.PALE["grey"], "CPML")]
for z0, z1, col, lab in layers:
    cv.rect(W0, z0 + 2, W1 - W0, z1 - z0, fc=col, ec=fs.LINE, lw=0.4)
    cv.text(W0 + 1.2, (z0 + z1) / 2 + 2 + {"silica": 1.5, "air": -1.5}.get(lab, 0), lab, size=fs.FS["tiny"], ha="left", color=fs.MUTED)
for z in (7.6, 8.4, 9.2, 33.8, 34.6, 35.4):
    cv.line([W0, W1], [z, z], color=fs.ADJ, lw=0.9)
cv.text(W1 - 1, 10.4, "record", size=fs.FS["tiny"], ha="right", color=fs.ADJ)
cv.text(W1 - 1, 32.6, "record", size=fs.FS["tiny"], ha="right", color=fs.ADJ)
cv.arrow((W1 - 18, 13), (W1 - 18, 29), color=fs.FWD, lw=0.7)
cv.text(W1 - 19, 21, "forward", size=fs.FS["tiny"], ha="right")
cv.arrow((W1 - 13, 29), (W1 - 13, 13), color=fs.REV, lw=0.7)
cv.text(W1 - 12, 21, "reverse", size=fs.FS["tiny"], ha="left", color=fs.REV)
fs.letter(fig, 1, 92, "a")

# (d) forward and gradient time on the 9.6 um domain
ax = fs.axes_mm(fig, 70, 57, 44, 33)
fx = next(d for d in FX if d.get("finite") and abs(d["L_um"] - b0["L_um"]) < 1e-6)
bars = [("learned\n60 nm", fs.OURS, b0["learned60_forward_s"], b0["learned60_gradient_s"]),
        ("TorchFDTD*\n20 nm", fs.SCHEME["torchfdtd"], b0["tfd20_forward_s"], None),
        ("FDTDX\n20 nm", fs.SCHEME["fdtdx"], fx["best_s"], None)]
bw = 0.36
for i_, (lab, col, vf, vg) in enumerate(bars):
    off = bw / 2 if vg is not None else 0.0
    for dx, v, kw in ((-off, vf, dict(color=col)), (off, vg, dict(color="white", edgecolor=col, hatch="//////", lw=0.6))):
        if v is None:
            continue
        ax.bar(i_ + dx, v, bw * 0.92, **kw)
        ax.text(i_ + dx, v * 1.15, f"{v:.1f}" if v < 100 else f"{v:.0f}", ha="center", fontsize=fs.FS["tiny"])
ax.bar([0], [0], color=fs.GREY if hasattr(fs, "GREY") else "0.5", label="forward")
ax.bar([0], [0], color="white", edgecolor="0.4", hatch="//////", lw=0.6, label="gradient")
ax.legend(loc="upper right", fontsize=fs.FS["tiny"], frameon=False, handlelength=1.2, borderaxespad=0.2)
ax.set_yscale("log")
ax.set_ylim(0.5, 3e3)
ax.set_xlim(-0.6, len(bars) - 0.4)
ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=fs.FS["tiny"] - 0.5)
ax.minorticks_off()
ax.set_ylabel("Time (s)")
fs.letter(fig, 59, 92, "b")

# (e, f) one design iteration of the lens
ax = fs.axes_mm(fig, 12, 9.5, 44, 33)
it = lambda h: h["history"][1]["sec"] - h["history"][0]["sec"]           # an iteration without binary evaluation
names = [("learned", "learned\n60 nm", fs.OURS), ("classical", "classical\n60 nm", fs.META), ("fine", "direct\n20 nm", fs.HOST)]
v = [it(H[k]) for k, *_ in names]
ax.bar(range(3), v, 0.62, color=[c for *_, c in names])
for i, vi in enumerate(v):
    ax.text(i, vi * 1.12, f"{vi:.1f} s", ha="center", fontsize=fs.FS["small"])
ax.set_yscale("log")
ax.set_ylim(1, 600)
ax.set_xticks(range(3), [n for _, n, _ in names], fontsize=fs.FS["tiny"])
ax.set_ylabel("Time per design iteration (s)")
fs.letter(fig, 1, 45, "c")

ax = fs.axes_mm(fig, 70, 9.5, 44, 33)
m = [H[k]["history"][-1]["peak_gib"] for k, *_ in names]
ax.bar(range(3), m, 0.62, color=[c for *_, c in names])
for i, vi in enumerate(m):
    ax.text(i, vi * 1.12, f"{vi:.1f}", ha="center", fontsize=fs.FS["small"])
ax.set_yscale("log")
ax.set_ylim(1, 300)
ax.set_xticks(range(3), [n for _, n, _ in names], fontsize=fs.FS["tiny"])
ax.set_ylabel("Peak GPU memory (GiB)")
fs.letter(fig, 59, 45, "d")
fs.save(fig, "fig4_cost")

# Supplementary figure (old panels b, c): exactness of the chain and time per cell and step
V = fs.read_json(fs.FIGDATA / "sin_validation.json")
P = fs.read_json(fs.FIGDATA / "prep_sin.json")
Bn = fs.read_json(B0 / "out2" / "bench_sin_H3840.json")["rows"]
b0 = Bn[0]
FX = [fs.read_json(p) for p in sorted((B0 / "out").glob("bench_fdtdx_sin_*.json"))]
fig = fs.figure(48)
# (b) exactness
ax = fs.axes_mm(fig, 35, 9.5, 44, 33)
E = V["exact"]
rows = [("solver, adjoint", E["forward"], max([E["grad_tensors"], *E["grad_pole_weights"]])),
        ("time-reversed reconstruction", None, max([E["reverse_grad_tensors"], *E["reverse_grad_pole_weights"]])),
        ("subpixel smoothing", max(P["kottke_T"], P["kottke_W"]), P["kottke_grad"]),
        ("correction network", P["closure_out"], max(P["closure_grad_T"], P["closure_grad_d"]))]
y = np.arange(len(rows))[::-1]
for yi, (lab, f, g) in zip(y, rows):
    if f is not None:
        ax.plot(f, yi + 0.13, "o", color=fs.OURS, ms=3.2)
    ax.plot(g, yi - 0.13, "s", color=fs.ADJ, ms=3.0)
ax.set_xscale("log")
ax.set_xlim(1e-17, 1e-9)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_yticks(y, [r[0] for r in rows], fontsize=fs.FS["small"])
ax.set_xlabel("Relative difference")
ax.plot([], [], "o", color=fs.OURS, ms=3.2, label="fields")
ax.plot([], [], "s", color=fs.ADJ, ms=3.0, label="gradient")
ax.legend(loc="upper right")
fs.letter(fig, 1, 45.5, "a")

# (c) time per cell and step
ax = fs.axes_mm(fig, 125, 9.5, 44, 33)
cs60 = b0["cells60"] * b0["steps60"]
cs20 = b0["yee20_cells"] * b0["yee20_steps"]
items = [("learned 60 nm", b0["learned60_forward_s"] / cs60, fs.OURS), ("classical 60 nm", b0["classical60_forward_s"] / cs60, fs.META),
         ("our 20 nm", b0["yee20_forward_s"] / cs20, fs.HOST)]
if "tfd20_forward_s" in b0:
    items.append(("TorchFDTD 20 nm*", b0["tfd20_forward_s"] / (b0["tfd20_cells"] * b0["tfd20_steps"]), fs.SCHEME["torchfdtd"]))
for d in FX:
    if d.get("finite"):
        items.append(("FDTDX 20 nm", d["ns_per_cell_step"] * 1e-9, fs.SCHEME["fdtdx"]))
        break
x = np.arange(len(items))
ax.barh(x[::-1], [1e9 * i[1] for i in items], 0.62, color=[i[2] for i in items])
for xi, it in zip(x[::-1], items):
    ax.text(1e9 * it[1] * 1.03, xi, f"{1e9 * it[1]:.2f}", va="center", fontsize=fs.FS["tiny"])
ax.set_yticks(x[::-1], [i[0] for i in items], fontsize=fs.FS["tiny"])
ax.set_xlabel("ns per cell and step")
ax.set_xlim(0, 1.25 * max(1e9 * i[1] for i in items))
fs.letter(fig, 96, 45.5, "b")

fs.save(fig, "figS_cost")
print("iteration s", dict(zip(("learned", "classical", "fine"), np.round(v, 2))), "peak", np.round(m, 1))
print(json.dumps({k: round(1e9 * val, 3) for k, val in [(i[0], i[1]) for i in items]}))
