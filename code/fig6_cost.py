"""Fig. 6: cost on one GPU. (a) Time per cell and time step of each solver on the TiO2 problem; (b) forward time and
(c) gradient time against the width of the periodic domain; (d) share of the GPU time of one learned-grid gradient
per operation. Same problem for every code: 1.2 um TiO2 layer on silica, 60 fs, nine wavelengths.
usage: python fig6_cost.py"""
import json
import re

import numpy as np

import figstyle as fs

fs.apply()
R = fs.PODRUNS
rows = []
for name in ("bench3d_p4.log", "bench3d_big_p5.log"):
    path = R / "logs" / name
    fs.INPUTS[str(path)] = __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("{"):
            rows.append(json.loads(line))
FX = {f"{d['L_um']:g}{'d' if d['dispersive'] else 'n'}{'g' if d['grad'] else 'f'}": d
      for d in (fs.read_json(p) for p in sorted((R / "fdtdx_bench").glob("*.json")))}
MP = {f"{d['L_um']:g}{'d' if d['dispersive'] else 'n'}": d for d in (fs.read_json(p) for p in sorted((R / "meep_bench").glob("*np64.json")))}
S = fs.read_json(fs.FIGDATA / "session_measurements.json")


def first(key, L):
    for r in rows:
        if r["L_um"] == L and key in r:
            return r[key]
    return None


def latest(key, L):
    v = None
    for r in rows:
        if r["L_um"] == L and key in r:
            v = r[key]
    return v


cs20 = {L: first("cells20", L) * first("steps20", L) for L in (4.8, 9.6, 19.2) if first("cells20", L)}
fig = fs.figure(60)
y0, h = 9, 42

# (a) time per cell-step
ax = fs.axes_mm(fig, 30, y0, 30, h)
l60 = latest("l60_forward_s", 19.2) / (latest("cells60", 19.2) * latest("steps60", 19.2)) * 1e9
items = [("MEEP, 64 CPU cores", MP["9.6d"]["ns_per_cell_step"], fs.SCHEME["meep"]),
         ("FDTDX 20 nm", FX["19.2df"]["ns_per_cell_step"], fs.ERR),
         ("Yee 20 nm + poles", first("yee20_forward_s", 9.6) / cs20[9.6] * 1e9, fs.HOST),
         ("TorchFDTD 20 nm*", latest("tfd20_forward_s", 19.2) / cs20[19.2] * 1e9, "#9aa3ab"),
         ("learned 60 nm", l60, fs.OURS),
         ("learned, per 20 nm\ncell and step", l60 / 59.5, fs.OURS)]
y = np.arange(len(items))[::-1]
ax.barh(y, [v for _, v, _ in items], 0.62, color=[c for _, _, c in items])
ax.barh(y[-1], items[-1][1], 0.62, color="white", edgecolor=fs.OURS, hatch="////", lw=0.5)
for yi, (_, v, _) in zip(y, items):
    ax.text(v * 1.3, yi, f"{v:.3g} ns", va="center", fontsize=fs.FS["tiny"])
ax.set_xscale("log")
ax.set_xlim(1e-3, 300)
ax.set_yticks(y, [t for t, _, _ in items], fontsize=fs.FS["tiny"])
ax.set_xlabel("Time per cell and step (ns)")
fs.letter(fig, 1, y0 + h + 3, "a")


def series(ax, pts, col, mk, lab, open_=False):
    pts = [(L, t) for L, t in pts if t is not None]
    if pts:
        ax.loglog(*zip(*pts), "-" + mk, color=col, ms=3.2, lw=0.9, label=lab, mfc="white" if open_ else col)


# (b) forward time against domain width
ax = fs.axes_mm(fig, 74, y0, 31, h)
series(ax, [(L, latest("l60_forward_s", L)) for L in (4.8, 9.6, 19.2, 38.4)], fs.OURS, "o", "learned 60 nm")
series(ax, [(L, latest("tfd20_forward_s", L)) for L in (4.8, 9.6, 19.2)], "#9aa3ab", "s", "TorchFDTD 20 nm*")
series(ax, [(L, first("yee20_forward_s", L)) for L in (4.8, 9.6)], fs.HOST, "D", "Yee 20 nm + poles")
series(ax, [(L, FX.get(f"{L:g}df", {}).get("best_s")) for L in (4.8, 9.6, 19.2)], fs.ERR, "^", "FDTDX 20 nm")
series(ax, [(L, MP.get(f"{L:g}d", {}).get("run_s")) for L in (4.8, 9.6)], fs.SCHEME["meep"], "v", "MEEP, 64 cores")
ax.set_xlabel("Domain width (µm)")
ax.set_ylabel("Forward simulation (s)")
ax.set_xticks([4.8, 9.6, 19.2, 38.4], ["4.8", "9.6", "19.2", "38.4"])
ax.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
ax.set_ylim(0.03, 3e5)
ax.legend(loc="upper left", fontsize=fs.FS["tiny"])
fs.letter(fig, 64, y0 + h + 3, "b")

# (c) gradient time against domain width
ax = fs.axes_mm(fig, 116, y0, 27, h)
series(ax, [(L, latest("l60_gradient_s", L)) for L in (9.6, 19.2)], fs.OURS, "o", "learned 60 nm")
series(ax, [(L, first("yee20_gradient_s", L)) for L in (4.8, 9.6)], fs.HOST, "D", "Yee 20 nm + poles")
series(ax, [(4.8, FX["4.8ng"]["best_s"])], fs.ERR, "^", "FDTDX, no poles")
series(ax, [(4.8, FX["4.8dg"]["best_s"])], fs.ERR, "^", "FDTDX, poles (NaN)", open_=True)
ax.set_xlabel("Domain width (µm)")
ax.set_ylabel("Gradient (s)")
ax.set_xticks([4.8, 9.6, 19.2], ["4.8", "9.6", "19.2"])
ax.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
ax.set_xlim(3.8, 25)
ax.set_ylim(0.5, 3e4)
ax.legend(loc="upper left", fontsize=fs.FS["tiny"])
fs.letter(fig, 106, y0 + h + 3, "c")

# (d) share of GPU time per operation (one gradient, 19.2 um)
K = S["kernel_shares_percent_rtxpro6000_19p2um_phase4"]
groups = [("curl and CPML", ["fe1", "f3", "a3b", "a1b", "a1a", "a3a"]), ("poles and $M$", ["adefm", "adeam", "jsubam", "mst"]),
          ("$K_0$ stencil, E update", ["fe2"]), ("$N_0$ stencil, H update", ["f4"]), ("adjoint $F_2^{\\mathsf{T}}$", ["a2c"]),
          ("octant adjoint", ["o3a"]), ("copies and other", ["device copies", "torch elementwise", "index gather"])]
ax = fs.axes_mm(fig, 160, y0, 21, h)
v = [sum(K[k] for k in ks) for _, ks in groups]
y = np.arange(len(groups))[::-1]
ax.barh(y, v, 0.62, color=[fs.REF, fs.HOST, fs.OURS, fs.OURS, fs.ADJ, fs.ADJ, fs.LINE])
for yi, vi in zip(y, v):
    ax.text(vi + 0.8, yi, f"{vi:.0f}%", va="center", fontsize=fs.FS["tiny"])
ax.set_yticks(y, [g for g, _ in groups], fontsize=fs.FS["tiny"])
ax.set_xlim(0, 34)
ax.set_xlabel("GPU time (%)")
fs.letter(fig, 146, y0 + h + 3, "d")
fs.save(fig, "fig6_cost", notes=["TorchFDTD: non-dispersive fused forward path (marked *).",
                                  "Final timings after the last optimizations pending (phase-6 rerun)."])
