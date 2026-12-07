"""Fig. 8 (old panels a, b, d) and Supplementary Fig. delayerr (old Figs. 7c, 8c): the group delay a lens needs grows with its aperture, and with it the height a stack must have. (a) Required and delivered delay
of the 16-layer learned lenses across the aperture, each with its single-pass estimate. (b) Fine-grid focal intensity of the learned lenses
against the ratio of the required delay in the outer ring to the single-pass estimate. (c) Rms delay error against the same ratio. (d) Stack
height at which the single-pass estimate equals the requirement, against diameter and NA, and the heights and apertures studied here.
usage: python fig8_scaling.py"""
import numpy as np

import figstyle as fs

fs.apply()
T = fs.read_json(fs.FIGDATA / "lens_table.json")
MK = {"D10, H 3.84": "o", "D10, H 1.92": "s", "D20, H 3.84": "^", "D25, H 3.84": "D", "D30, H 3.84": "v"}
COL = {"D10, H 1.92": fs.BLUES[0], "D20, H 3.84": fs.BLUES[1], "D25, H 3.84": fs.BLUES[2], "D30, H 3.84": fs.BLUES[3]}
SH = {1: fs.BLUES[0], 4: fs.BLUES[1], 16: fs.BLUES[3]}
fig = fs.figure(50)                                                # 1 x 3, panels 4:3
XS = [12, 72, 0, 132]
W, H, B = 44, 33, 11.5
pick = lambda case, nl, arm: next(r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == arm)
lb = lambda c: c.replace(", H ", ", $H$=")

ax = fs.axes_mm(fig, XS[0], B, W, H)
for case, col in COL.items():
    r = pick(case, 16, "learned")
    g = r["gd"]
    x = np.array(g["r"]) / (r["D"] / 2)
    ax.plot(x, np.array(g["delivered"]) - g["free_offset_um"], "-", marker=MK[case], ms=2.2, color=col, lw=0.8, label=lb(case))
    ax.plot(x, g["required"], ":", color=col, lw=0.8)
    ax.plot([1.0, 1.06], [g["bound"]] * 2, "-", color=col, lw=1.4, clip_on=False)
ax.set(xlabel="Radius / aperture radius", ylabel="Group delay × c (μm)", xlim=(0, 1.06), ylim=(-1, 10))
ax.legend(loc="upper left", fontsize=fs.FS["tiny"])
fs.letter(fig, 1, 47.5, "a")

ratio = lambda r: r["gd"]["required"][-1] / r["gd"]["bound"]
ax = fs.axes_mm(fig, XS[1], B, W, H)
for nl, col in SH.items():
    rr = sorted((r for r in T if r["layers"] == nl and r["arm"] == "learned" and r["gd"]), key=ratio)
    ax.plot([ratio(r) for r in rr], [np.mean(r["fine"]) for r in rr], "-", color=col, lw=0.8, label=f"{nl} layer" + ("s" if nl > 1 else ""), zorder=2)
    for r in rr:
        ax.plot(ratio(r), np.mean(r["fine"]), MK[r["case"]], color=col, ms=2.6, zorder=3)
ax.axvline(1, color=fs.ERR, lw=0.5, ls=":")
ax.set(xlabel="Required delay /\nsingle-pass estimate", ylabel="Focal intensity / ideal lens", xlim=(0.5, 2.1), ylim=(0, 0.95))
ax.legend(loc="upper right", fontsize=fs.FS["tiny"])
fs.letter(fig, 61, 47.5, "b")

g0 = T[0]["gd"]
# (d) analytic: the path difference at the rim of an aperture in air, over dn_g = 0.74
ax = fs.axes_mm(fig, XS[3], B, W, H)
D = np.geomspace(5, 5000, 60)
dng = g0["bound"] / (T[0]["H"] * 1e-3)
for NA, col, ls in ((0.7, fs.BLUES[3], "-"), (0.5, fs.BLUES[2], "--"), (0.3, fs.BLUES[1], "-."), (0.1, fs.BLUES[0], ":")):
    th = np.arcsin(NA)
    Lreq = D / 2 / np.tan(th) * (1 / np.cos(th) - 1)
    ax.loglog(D, Lreq / dng, ls, color=col, lw=0.9, label=f"NA {NA}")
seen = set()
for r in T:
    key = (r["D"], r["H"])
    if key in seen:
        continue
    seen.add(key)
    ax.plot(r["D"], r["H"] * 1e-3, "o", color=fs.ERR, ms=2.4)
ax.set(xlabel="Diameter (μm)", ylabel="SiN height,\nestimate (μm)", xlim=(5, 5000), ylim=(0.3, 2000))
ax.legend(loc="upper left", fontsize=fs.FS["tiny"])
fs.letter(fig, 121, 47.5, "c")
fs.save(fig, "fig8_scaling")

# Supplementary figure: rms delay error against the number of layers (old Fig. 7c) and against the delay ratio (old Fig. 8c)
T = fs.read_json(fs.FIGDATA / "lens_table.json")
fig = fs.figure(50, width_mm=120)
ax = fs.axes_mm(fig, 12, 11.5, 44, 33)
tol = g0["tol_um"]
for case, m in MK.items():
    for arm, col, ls in (("classical", fs.META, "--"), ("learned", fs.OURS, "-")):
        rr = sorted((r for r in T if r["case"] == case and r["arm"] == arm and r["gd"]), key=lambda r: r["layers"])
        if rr:
            ax.plot([r["layers"] for r in rr], [r["gd"]["residual_rms_um"] for r in rr], ls, marker=m, ms=2.6, color=col, lw=0.8, mfc=col if arm == "learned" else "none", mew=0.6)
ax.axhline(tol, color=fs.MUTED, lw=0.5, ls=":")
ax.text(16, tol * 1.04, "tolerance", fontsize=fs.FS["tiny"], color=fs.MUTED, ha="right", va="bottom")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
ax.minorticks_off()
ax.set(xlabel="Layers at equal height", ylabel="Rms delay error (μm)", ylim=(0.03, 4))
fs.letter(fig, 1, 47.5, "a")

ax = fs.axes_mm(fig, 72, 11.5, 44, 33)
for nl, col in SH.items():
    rr = sorted((r for r in T if r["layers"] == nl and r["arm"] == "learned" and r["gd"]), key=ratio)
    ax.plot([ratio(r) for r in rr], [r["gd"]["residual_rms_um"] for r in rr], "-", color=col, lw=0.8, zorder=2)
    for r in rr:
        ax.plot(ratio(r), r["gd"]["residual_rms_um"], MK[r["case"]], color=col, ms=2.6, zorder=3)
ax.axhline(g0["tol_um"], color=fs.MUTED, lw=0.5, ls=":")
ax.axvline(1, color=fs.ERR, lw=0.5, ls=":")
ax.set_yscale("log")
ax.set(xlabel="Required delay /\nsingle-pass estimate", ylabel="Rms delay error (μm)", xlim=(0.5, 2.1), ylim=(0.03, 4))
fs.letter(fig, 61, 47.5, "b")

fs.save(fig, "figS_delayerr")
