"""Fig. 3 and the supplementary figure on generality.
Fig. 3: (a) mean error of every model on the three test sets, (b) error per structure against its highest index, (c) field above the
structure and at the wavelength with the largest difference between the errors of the classical and the learned grid (all 60 structures, all valid
wavelengths), reference and models, with the differences from the reference.
figS_fieldsgen: the same maps for the three-dimensional random structure with the largest difference in each test set, without the one of Fig. 3.
figS_general: (a) error against cells per wavelength, (b) oblique Bloch incidence, (c) waveguide devices.
PEDS and the learned grid always have the same number of training iterations (4,000 if runs/held_orders.npz holds that PEDS run, else 1,500).
usage: python fig3_general.py [EVAL.json]     also writes paper/figdata/general_numbers.json"""
import json
import sys
from pathlib import Path

import numpy as np

import figstyle as fs

fs.apply()
G = fs.ROOT / "runs_local" / "general"
Z = fs.read_npz(fs.ROOT / "runs" / "held_orders.npz")
OUR, THEIR, ITER = ("L0", "peds4000", 4000) if "peds4000" in Z else ("m0", "peds1500", 1500)
E = fs.read_json(sys.argv[1] if len(sys.argv) > 1 else G / "L0" / "eval.json")
PEDS = "#D98E04"
SETS = (("train", "unseen\nstructures"), ("gap", "unseen\nindices"), ("si", "silicon"))
SCH = (("classical", "classical 60 nm", fs.META), (THEIR, "PEDS 60 nm", PEDS), (OUR, "learned 60 nm", fs.OURS), ("yee20", "corrected 20 nm", fs.HOST))
THREE = [s for s in SCH if s[0] != THEIR]
meta, lam = json.loads(str(Z["meta"])), Z["lam"]
err = lambda m, k: 100 * np.array(m["error"][k])[m["valid"]].mean()
of = {s: [i for i, m in enumerate(meta) if m["set"] == s] for s, _ in SETS}
avg = {s: {k: float(np.mean([err(meta[i], k) for i in v])) for k, *_ in SCH} for s, v in of.items()}
num = dict(mean={s: dict(classical=v["classical"], learned=v[OUR], yee20=v["yee20"], peds=v[THEIR]) for s, v in avg.items()}, iterations=ITER,
           below={s: {k: int(sum(err(meta[i], OUR) < err(meta[i], q) for i in v)) for k, q in (("classical", "classical"), ("peds", THEIR), ("yee20", "yee20"))} for s, v in of.items()})


def pick(s):
    """(structure, wavelength index) with the largest gap: of all structures (s None), or of the other three-dimensional random ones of a set."""
    d = np.array([np.where(m["valid"], np.array(m["error"]["classical"]) - np.array(m["error"][OUR]), -np.inf) for m in meta])
    if s is not None:
        d[[m["set"] != s or m["family"] != "field" for m in meta]] = -np.inf
        d[pick(None)[0]] = -np.inf
    return tuple(int(v) for v in np.unravel_index(d.argmax(), d.shape))


def field(k, i, f, x, z, y):
    """Re Ex above the exit plane from the orders (time convention exp(-i w t))."""
    c = Z[k][i][f][0]                                                    # (ky, kx)
    q = 2 * np.pi * np.fft.fftfreq(c.shape[0], 1 / c.shape[0]) / float(Z["period"])
    kz = np.sqrt((2 * np.pi * meta[i]["n_sup"] / lam[f]) ** 2 - q[:, None] ** 2 - q[None, :] ** 2 + 0j)
    a = c * np.exp(1j * q * y)[:, None]
    return np.einsum("yx,zyx,xp->zp", a, np.exp(1j * kz[None] * z[:, None, None]), np.exp(1j * q[:, None] * x[None, :])).real


def maps(fig, x0, y0, s, w=24.5, gap=2.0, head=True):
    """Two rows of square maps: fields, and the structure with the differences from the reference."""
    i, f = pick(s)
    L = float(Z["period"])
    x = (np.arange(180) + 0.5) * L / 180
    F = {k: field(k, i, f, x, x, L / 2) for k in ("ref", "classical", THEIR, OUR)}
    v = abs(F["ref"]).max()
    ext = (0, L / 1e3, 0, L / 1e3)
    info = dict(index=i, set=meta[i]["set"], orders={k: 100 * meta[i]["error"][k][f] for k, *_ in SCH}, wavelength=float(lam[f]), n_hi=meta[i]["n_hi"], n_lo=meta[i]["n_lo"], family=meta[i]["family"], window={})
    for j, (k, lab, col) in enumerate((("ref", "reference", fs.INK), *SCH[2::-1])):
        for r in (0, 1):
            ax = fs.axes_mm(fig, x0 + j * (w + gap), y0 + (1 - r) * (w + gap), w, w)
            if r == 1 and j == 0:
                b = -int(Z["z_lo"]) // 20
                ax.imshow(np.sqrt(Z["cut"][i][b - 15:b + 75]), origin="lower", extent=(0, L / 1e3, -0.3, 1.5), cmap="Greys", vmin=0.8, vmax=4.2, rasterized=True)
                ax.set_yticks([0, 1])
            else:
                d = F[k] if r == 0 else F[k] - F["ref"]
                im = ax.imshow(d / v, origin="lower", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="bilinear", rasterized=True)
                if r == 1:
                    info["window"][k] = 100 * float(np.linalg.norm(d) / np.linalg.norm(F["ref"]))
                    ax.text(0.95, 0.94, f"{info['window'][k]:.0f}%", transform=ax.transAxes, ha="right", va="top", fontsize=fs.FS["small"],
                            bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85))
                ax.set_yticks([0, 1], None if j == 0 else ["", ""])
            ax.set_xticks([0, 1], ["0", "1"] if r == 1 else ["", ""])
            if r == 1:
                ax.set_xlabel(r"$x$ (µm)")
            if j == 0:
                ax.set_ylabel(r"$z$ (µm)")
            if r == 0 and head:
                ax.set_title(lab, color=col, pad=2.5)
    W, H = fig.ncs_size
    cx = x0 + 4 * (w + gap)
    cb = fig.colorbar(im, cax=fs.axes_mm(fig, cx, y0, 2.0, 2 * w + gap), ticks=[-1, 0, 1])
    cb.ax.tick_params(length=1.5)
    for r, t in ((0, r"Re $E_x$"), (1, "differences")):
        fig.text((x0 - 10.5) / W, (y0 + (1 - r) * (w + gap) + w / 2) / H, t, rotation=90, ha="center", va="center", fontsize=fs.FS["small"], color=fs.MUTED)
    return info


# ---------------------------------------------------------------- Fig. 3
fig = fs.figure(72)
ax = fs.axes_mm(fig, 10, 43, 41, 24)
for j, (k, lab, col) in enumerate(SCH):
    ax.bar(np.arange(3) + (j - 1.5) * 0.2, [avg[s][k] for s, _ in SETS], 0.18, color=col, label=lab)
ax.set_xticks(range(3), [t for _, t in SETS])
ax.tick_params(axis="x", length=0)
ax.set(ylabel="Mean error (%)", ylim=(0, 60))
ax.legend(loc="upper left", fontsize=fs.FS["tiny"], handlelength=1.0)
fs.letter(fig, 0.5, 68.5, "a")
ax = fs.axes_mm(fig, 10, 8.5, 41, 24)
for a, b in ((1.6, 2.2), (2.5, 3.0)):
    ax.axvspan(a, b, color=fs.GRID, lw=0, zorder=0)
    ax.text((a + b) / 2, 1.25, "trained", fontsize=fs.FS["tiny"], color=fs.MUTED, ha="center")
for k, lab, col in (SCH[0], SCH[2]):
    ax.semilogy([m["n_hi"] for m in meta], [err(m, k) for m in meta], "o", color=col, ms=2.2, mfc=col if k == OUR else "none", mew=0.6)
ax.set(xlabel="Highest index of the structure", ylabel="Error (%)", xlim=(1.55, 3.6), ylim=(1, 200))
fs.letter(fig, 0.5, 34, "b")
num["map"] = maps(fig, 70, 9.5, None)
fs.letter(fig, 57, 68.5, "c")
fs.save(fig, "fig3_general")

# ---------------------------------------------------------------- the same maps for one more structure of each test set
fig = fs.figure(189)
for j, (s, _) in enumerate(SETS):
    num[f"map_{s}"] = maps(fig, 40, 132 - 61.25 * j, s)
    fs.letter(fig, 27, 185.5 - 61.25 * j, "abc"[j])
fs.save(fig, "figS_fieldsgen")

# ---------------------------------------------------------------- resolution, oblique incidence, waveguides
fig = fs.figure(48)
W, H, XS = 44, 33, (12, 73, 134)
at = lambda i: fs.axes_mm(fig, XS[i], 10.5, W, H)
ax = at(0)
edges = np.array([3.5, 4, 5, 6, 8, 10, 14, 20])
ppw = np.concatenate([(lam / (60 * m["n_hi"]))[m["valid"]] for m in meta])
num["ppw"] = dict(edges=edges.tolist(), count=np.histogram(ppw, edges)[0].tolist())
for k, lab, col in THREE:
    e = 100 * np.concatenate([np.array(m["error"][k])[m["valid"]] for m in meta])
    b = [float(e[(ppw >= a) & (ppw < c)].mean()) for a, c in zip(edges[:-1], edges[1:])]
    num["ppw"]["learned" if k == OUR else k] = b
    ax.loglog(np.sqrt(edges[:-1] * edges[1:]), b, marker="o", color=col, ms=2.2, lw=1.0, ls="--" if k == "classical" else "-", label=lab)
ax.set(xlabel="Cells per wavelength, densest medium", ylabel="Mean error (%)", xlim=(3.4, 20), ylim=(1, 100))
ax.set_xticks([4, 6, 10, 15], ["4", "6", "10", "15"])
ax.minorticks_off()
ax.legend(loc="lower left", fontsize=fs.FS["tiny"])
ax = at(1)
B, KEY = E["bloch"], ("classical", "learned", "yee20")
mean = lambda r, k: 100 * np.array(r[k])[r["valid"]].mean()
angles = sorted({r["angle"] for r in B})
num["bloch"] = {}
for dx, k, (_, lab, col) in zip((-3, 0, 3), KEY, THREE):
    v = [[mean(r, k) for r in B if r["angle"] == a] for a in angles]
    num["bloch"][k] = [float(np.mean(x)) for x in v]
    ax.semilogy([a + dx for a, x in zip(angles, v) for _ in x], [y for x in v for y in x], "o", color=col, ms=2.4, mfc="none", mew=0.6)
    ax.semilogy([a + dx for a in angles], num["bloch"][k], "_", color=col, ms=7, mew=1.4)
num["bloch"]["n"] = len(B)
num["bloch"]["below_classical"] = int(sum(mean(r, "learned") < mean(r, "classical") for r in B))
num["bloch"]["below20"] = int(sum(mean(r, "learned") < mean(r, "yee20") for r in B))
ax.set_xticks(angles)
ax.minorticks_off()
ax.set(xlabel="Angle of incidence (degrees)", ylabel="Error (%)", xlim=(7, 68), ylim=(1, 250))
ax = at(2)
NAMES = (("si_bend", "bend"), ("si_coupler", "coupler"), ("si_free0", "Si 1"), ("si_free1", "Si 2"), ("tio2_free0", "2.4, 1"), ("tio2_free1", "2.4, 2"),
         ("sin_free0", "2.0, 1"), ("sin_free1", "2.0, 2"))
Q = {r["name"]: r for r in E.get("guide", [])}
names = [(a, b) for a, b in NAMES if a in Q]
num["guide"] = {a: {k: 100 * float(np.mean(Q[a][k]["error"])) for k in KEY} for a, _ in names}
for j, (k, (_, lab, col)) in enumerate(zip(KEY, THREE)):
    ax.bar(np.arange(len(names)) + (j - 1) * 0.27, [num["guide"][a][k] for a, _ in names], 0.25, color=col)
ax.set_yscale("log")
ax.set_xticks(range(len(names)), [b for _, b in names], rotation=40, ha="right", rotation_mode="anchor")
ax.tick_params(axis="x", length=0)
ax.set(ylabel="Error of mode amplitudes (%)", ylim=(0.2, 40))
for i in range(3):
    fs.letter(fig, XS[i] - 11, 45, "abc"[i])
fs.save(fig, "figS_general")

last = lambda d: fs.read_json(d / "history.json")["hist"][-1]
P = fs.ROOT / "runs" / "peds"
num["size"] = dict(learned={n: 100 * last(d)["train"] for n, d in ((16, G / "a_n16"), (60, G / "a_n60"), (168, G / "m0")) if (d / "history.json").exists()},
                   peds={n: 100 * last(P / f"corrected_n{n}")["train"] for n in (16, 60, 168)})
if "time" in E:
    num["updates_ratio"] = E["time"]["updates_20"] / E["time"]["updates_60"]
(fs.FIGDATA / "general_numbers.json").write_text(json.dumps(num, indent=1), encoding="utf-8")
print(json.dumps({k: num[k] for k in ("iterations", "mean", "below", "map", "map_train", "map_gap", "map_si")}, indent=1))
