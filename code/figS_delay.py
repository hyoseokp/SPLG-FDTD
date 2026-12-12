"""Supplementary Figs. layers and aperture: group delay and focal intensity of the lenses.
layers: (a) fine-grid focal intensity against the number of layers at equal height, (b) delivered and required delay across the aperture for
1, 4 and 16 layers (D = 10 um, H = 1.92 um, learned), (c) rms delay error against the number of layers, (d) focal intensity against the rms delay error.
aperture: (a) delay across the aperture of the 16-layer learned lenses, (b) power within the delay tolerance and (c) focal intensity against the ratio of the
required delay in the outer ring to the single-pass estimate, (d) height at which the single-pass estimate equals the requirement.
usage: python figS_delay.py"""
import numpy as np

import figstyle as fs

fs.apply()
T = fs.read_json(fs.FIGDATA / "lens_table.json")
MK = {"D10, H 3.84": "o", "D10, H 1.92": "s", "D20, H 3.84": "^", "D25, H 3.84": "D", "D30, H 3.84": "v"}
COL = {"D10, H 1.92": fs.BLUES[0], "D20, H 3.84": fs.BLUES[1], "D25, H 3.84": fs.BLUES[2], "D30, H 3.84": fs.BLUES[3]}
SH = {1: fs.BLUES[0], 4: fs.BLUES[1], 16: fs.BLUES[3]}
ARMS = (("classical", fs.META, "--"), ("learned", fs.OURS, "-"))
X, Y, W, H = (13, 80), (64, 11.5), 48, 36                          # 2 x 2 panels of 4:3
TINY = fs.FS["tiny"]
pick = lambda case, nl: next(r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == "learned")
ratio = lambda r: r["gd"]["required"][-1] / r["gd"]["bound"]
eta = lambda r: np.mean(r["fine"])
rms = lambda r: r["gd"]["residual_rms_um"]
g0 = T[0]["gd"]
layers = lambda nl: f"{nl} layer" + ("s" if nl > 1 else "")


def new_figure():
    """2 x 2 figure with the symbols of the lenses above the panels."""
    fig = fs.figure(110, width_mm=130)
    ax = fs.axes_mm(fig, X[0], 105.5, X[1] + W - X[0], 4)
    ax.axis("off")
    h = [ax.plot([], [], m, color=fs.MUTED, ms=2.6, label=c.replace(", H ", ", $H$="))[0] for c, m in MK.items()]
    ax.legend(handles=h, loc="center", ncol=5, fontsize=TINY, handletextpad=0.1, columnspacing=1.6, borderaxespad=0)
    return fig


def panel(fig, i, j, name):
    fs.letter(fig, X[j] - 11, Y[i] + H + 3, name)
    return fs.axes_mm(fig, X[j], Y[i], W, H)


def against_layers(ax, y):
    for case, m in MK.items():
        for arm, col, ls in ARMS:
            rr = sorted((r for r in T if r["case"] == case and r["arm"] == arm and (y is eta or r["gd"])), key=lambda r: r["layers"])
            if rr:
                ax.plot([r["layers"] for r in rr], [y(r) for r in rr], ls, marker=m, ms=2.6, color=col, lw=0.8, mfc=col if arm == "learned" else "none", mew=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.minorticks_off()
    ax.set_xlabel("Layers at equal height")


def against_ratio(ax, y):
    for nl, col in SH.items():
        rr = sorted((r for r in T if r["layers"] == nl and r["arm"] == "learned" and r["gd"]), key=ratio)
        ax.plot([ratio(r) for r in rr], [y(r) for r in rr], "-", color=col, lw=0.8, label=layers(nl), zorder=2)
        for r in rr:
            ax.plot(ratio(r), y(r), MK[r["case"]], color=col, ms=2.6, zorder=3)
    ax.axvline(1, color=fs.MUTED, lw=0.5, ls=":")
    ax.set(xlabel="Required delay / $H\\Delta n_g$", xlim=(0.5, 2.1))


def tolerance(ax):
    ax.axhline(g0["tol_um"], color=fs.MUTED, lw=0.5, ls=":")
    ax.set_yscale("log")
    ax.set(ylabel="Rms delay error (μm)", ylim=(0.03, 4))


# ---- layers
fig = new_figure()
ax = panel(fig, 0, 0, "a")
against_layers(ax, eta)
ax.set(ylabel="Focal intensity / ideal lens", ylim=(0, 0.95))
ax.plot([], [], "-", color=fs.OURS, label="learned")
ax.plot([], [], "--", color=fs.META, label="classical")
ax.legend(loc="upper left")

ax = panel(fig, 0, 1, "b")
g16 = pick("D10, H 1.92", 16)["gd"]
r_, req, tol = np.array(g16["r"]), np.array(g16["required"]), g16["tol_um"]
ax.fill_between(r_, req - tol, req + tol, color=fs.GRID, lw=0, zorder=0)
ax.plot(r_, req, ":", color=fs.INK, lw=0.8, label="required")
for nl, col in SH.items():
    g = pick("D10, H 1.92", nl)["gd"]
    ax.plot(g["r"], np.array(g["delivered"]) - g["free_offset_um"], "-", marker="o", ms=1.8, color=col, label=layers(nl))
ax.axhline(g16["bound"], color=fs.ERR, lw=0.5, ls="--")
ax.text(0.15, g16["bound"] + 0.04, "$H\\Delta n_g$", fontsize=TINY, color=fs.ERR, va="bottom")
ax.set(xlabel="Radius (μm)", ylabel="Group delay × c (μm)", xlim=(0, 5), ylim=(-0.8, 2.3))
ax.legend(loc="lower right", fontsize=TINY)

ax = panel(fig, 1, 0, "c")
against_layers(ax, rms)
tolerance(ax)
ax.text(16, g0["tol_um"] * 1.04, "tolerance", fontsize=TINY, color=fs.MUTED, ha="right", va="bottom")

ax = panel(fig, 1, 1, "d")
k = 2 * np.pi / (np.arange(420, 671, 5) * 1e-3)
s = np.geomspace(0.03, 4, 100)
ax.plot(s, [np.mean(np.exp(-((k - k.mean()) * v) ** 2)) for v in s], ":", color=fs.INK, lw=0.8, label="Gaussian estimate")
for r in T:
    if r["gd"]:
        col = fs.OURS if r["arm"] == "learned" else fs.META
        ax.plot(rms(r), eta(r), MK[r["case"]], color=col, ms=2.6, mfc=col if r["arm"] == "learned" else "none", mew=0.6)
ax.set_xscale("log")
ax.set(xlabel="Rms delay error (μm)", ylabel="Focal intensity / ideal lens", xlim=(0.03, 8), ylim=(0, 0.95))
ax.legend(loc="upper right", fontsize=TINY)
fs.save(fig, "figS_layers")

# ---- aperture
fig = new_figure()
ax = panel(fig, 0, 0, "a")
for case, col in COL.items():
    r = pick(case, 16)
    g = r["gd"]
    x = np.array(g["r"]) / (r["D"] / 2)
    ax.plot(x, np.array(g["delivered"]) - g["free_offset_um"], "-", marker=MK[case], ms=2.2, color=col, lw=0.8)
    ax.plot(x, g["required"], ":", color=col, lw=0.8)
    ax.plot([1.0, 1.06], [g["bound"]] * 2, "-", color=col, lw=1.4, clip_on=False)
ax.set(xlabel="Radius / aperture radius", ylabel="Group delay × c (μm)", xlim=(0, 1.06), ylim=(-1, 10))

ax = panel(fig, 0, 1, "b")
against_ratio(ax, lambda r: 100 * r["gd"]["in_tolerance_free"])
ax.set(ylabel="Power arriving in time (%)", ylim=(0, 108))
ax.legend(loc="lower left", fontsize=TINY)

ax = panel(fig, 1, 0, "c")
against_ratio(ax, eta)
ax.set(ylabel="Focal intensity / ideal lens", ylim=(0, 0.95))

ax = panel(fig, 1, 1, "d")                                         # analytic: path difference at the rim of an aperture in air, over dn_g
D = np.geomspace(5, 5000, 60)
dng = g0["bound"] / (T[0]["H"] * 1e-3)
for NA, col, ls in ((0.7, fs.BLUES[3], "-"), (0.5, fs.BLUES[2], "--"), (0.3, fs.BLUES[1], "-."), (0.1, fs.BLUES[0], ":")):
    th = np.arcsin(NA)
    ax.loglog(D, D / 2 / np.tan(th) * (1 / np.cos(th) - 1) / dng, ls, color=col, lw=0.9, label=f"NA {NA}")
for d, h in sorted({(r["D"], r["H"]) for r in T}):
    ax.plot(d, h * 1e-3, "o", color=fs.ERR, ms=2.4)
ax.set(xlabel="Diameter (μm)", ylabel="SiN height, estimate (μm)", xlim=(5, 5000), ylim=(0.3, 2000))
ax.legend(loc="upper left", fontsize=TINY)
fs.save(fig, "figS_aperture")
