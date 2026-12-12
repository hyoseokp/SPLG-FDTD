"""Fig. 5, the only lens figure of the main text. (a) Cross-section of the learned 16-layer lens (D = 10 um, H = 1.92 um) and top views of four layers. (b) Intensity above it at
three wavelengths (focus_maps.py DESIGN_DIR 20 450,550,650 5.4). (c) Predicted and fine-grid focal intensity per wavelength of the learned
and the classical lens. (d) Prediction against the fine grid for all designs. (e) Objective against design time, with the design made directly on
the 20 nm grid (design_lens_d4_fine.py) and the designs from three random starts of each coarse model, evaluated on that grid.
Supplementary Fig. design: (a) layout of the lens, (b) objective during the optimization, (c) learned minus classical on the fine grid.
Supplementary Fig. focus: the learned lens, 20 nm exit fields, (a) x-z plane, (b) focal plane, (c) focal intensity, (d) focusing efficiency,
(e) spot width, (f) focus shift.
usage: python fig5_volumetric.py"""
import numpy as np
import torch
from matplotlib.colors import PowerNorm

import figstyle as fs

fs.apply()
T = fs.read_json(fs.FIGDATA / "lens_table.json")
pick = lambda case, nl, arm: next(r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == arm)
CASE = "D10, H 1.92"
L16, C16 = pick(CASE, 16, "learned"), pick(CASE, 16, "classical")
Mp = fs.read_npz(fs.ROOT / "runs_pod" / L16["path"] / "focus_maps_20nm.npz")
lam = np.arange(420, 671, 5)
MK = {"D10, H 3.84": "o", "D10, H 1.92": "s", "D20, H 3.84": "^", "D25, H 3.84": "D", "D30, H 3.84": "v"}
SH = {1: fs.BLUES[0], 4: fs.BLUES[1], 8: fs.BLUES[2], 16: fs.BLUES[3]}
TINY, SMALL = fs.FS["tiny"], fs.FS["small"]
lb = lambda c: c.replace(", H ", ", $H$=")
layers = lambda nl: f"{nl} layer" + ("s" if nl > 1 else "")
q = torch.load(fs.ROOT / "runs_pod" / L16["path"] / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"][0].numpy()   # (Z, Lq, Lq)
full = np.concatenate([q[:, :, ::-1], q], 2)
full = np.concatenate([full[:, ::-1], full], 1)
zl, c0, crop = full.shape[0] // 16, full.shape[-1] // 2, int(5.4 / 0.02)

# ---- main figure
fig = fs.figure(122, width_mm=150)
X, Y, W, H = (12, 58.5, 105), 9.5, 34, 36
Mw = fs.read_npz(fs.ROOT / "runs_pod" / L16["path"] / "focus_maps_20nm_wide.npz")
x, z, ZT, WM = Mw["x"], Mw["z"], 8.2, 40
HM = (ZT - z[0]) * WM / 10.8                                                # to scale
WS, WT, SHOWN = 34, 20, (1, 4, 8, 16)                                        # widths of the section and of a top view
ax = fs.axes_mm(fig, X[0], 99.5, WS, 2 * 1.92 * WS / 10.8)                   # height stretched twofold
ax.imshow(full[:, c0, c0 - crop:c0 + crop], cmap="Blues", vmin=-0.15, vmax=1.15, origin="lower", aspect="auto", extent=(-5.4, 5.4, 0, 1.92))
ax.set(xticks=[-5, 0, 5])
ax.set_xlabel("$x$ (μm)", labelpad=1)
ax.set_yticks([0, 1.92], ["0", "1.92"])
ax.set_ylabel("$z$ (μm)", labelpad=1)
for n in SHOWN:
    ax.annotate(str(n), (5.4, (n - 0.5) * 0.12), (3, 0), textcoords="offset points", fontsize=TINY, va="center", ha="left", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", lw=0.4, color=fs.INK, shrinkA=0, shrinkB=0))
for j, n in enumerate(SHOWN):
    ax = fs.axes_mm(fig, 136 - (4 - j) * WT - (3 - j) * 1.5, 96, WT, WT)
    ax.imshow(full[(n - 1) * zl, c0 - crop:c0 + crop, c0 - crop:c0 + crop], cmap="Blues", vmin=-0.15, vmax=1.15, origin="lower", extent=(-5.4, 5.4, -5.4, 5.4))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"layer {n}", fontsize=SMALL, pad=1.5)
fs.letter(fig, 1, 118, "a")
for j, L in enumerate(Mw["lam_nm"]):
    x0 = X[0] + j * (WM + 2)
    ax = fs.axes_mm(fig, x0, 60, WM, HM)
    im = ax.imshow(Mw["XZ"][j], origin="lower", aspect="auto", extent=(x[0], x[-1], z[0], z[-1]), cmap="magma", norm=PowerNorm(0.5, 0, 1), interpolation="bilinear")
    ax.axhline(float(Mw["f"]), color="white", lw=0.5, ls=":", alpha=0.8)
    ax.set(xlim=(-5.4, 5.4), ylim=(z[0], ZT), xticks=[-5, 0, 5], yticks=[2, 4, 6, 8])
    ax.set_xlabel("$x$ (μm)", labelpad=1)
    ax.set_title(f"{L:.0f} nm", fontsize=SMALL, pad=1.5)
    if j:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("Height above lens (μm)", labelpad=2)
cb = fig.colorbar(im, cax=fs.axes_mm(fig, x0 + WM + 1.5, 60, 1.4, HM), ticks=[0, 0.05, 0.2, 0.5, 1])
cb.ax.set_yticklabels(["0", "0.05", "0.2", "0.5", "1"])
cb.ax.tick_params(labelsize=TINY, length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
cb.set_label("Intensity / ideal focus", fontsize=TINY, labelpad=2.5)
fs.letter(fig, 1, 60 + HM + 1.5, "b")

ax = fs.axes_mm(fig, X[0], Y, W, H)
for r, col in ((L16, fs.OURS), (C16, fs.META)):
    ax.plot(lam, r["model"], "--", color=col, lw=0.8)
    ax.plot(lam, r["fine"], "-", color=col)
h1 = [ax.plot([], [], "-", color=c, label=l)[0] for c, l in ((fs.OURS, "learned"), (fs.META, "classical"))]
h2 = [ax.plot([], [], s, color=fs.MUTED, lw=w, label=l)[0] for s, w, l in (("--", 0.8, "predicted"), ("-", 1.2, "fine grid"))]
ax.set(xlabel="Wavelength (nm)", ylabel="Focal intensity / ideal lens", xlim=(420, 670), ylim=(0.5, 1.0))
ax.add_artist(ax.legend(handles=h1, loc="upper left", fontsize=TINY))
ax.legend(handles=h2, loc="lower right", fontsize=TINY)
fs.letter(fig, 1, Y + H + 2, "c")

ax = fs.axes_mm(fig, X[1], Y, W, H)
ax.plot([0, 0.95], [0, 0.95], color=fs.MUTED, lw=0.5)
for r in T:
    col = fs.OURS if r["arm"] == "learned" else fs.META
    ax.plot(np.mean(r["model"]), np.mean(r["fine"]), MK[r["case"]], color=col, ms=2.8, mfc=col if r["arm"] == "learned" else "none", mew=0.6)
for c, m in MK.items():
    ax.plot([], [], m, color=fs.MUTED, ms=2.8, label=lb(c))
ax.set(xlabel="Focal intensity, predicted", ylabel="Focal intensity, fine grid", xlim=(0, 0.95), ylim=(0, 0.95), xticks=[0, 0.2, 0.4, 0.6, 0.8])
ax.legend(loc="upper left", fontsize=TINY, handletextpad=0.1, labelspacing=0.15)
fs.letter(fig, X[1] - 10.5, Y + H + 2, "d")

# (e) objective against design time, iterations times the measured time per iteration of Fig. 4c
tau, B = 0.02, fs.ROOT / "runs_pod" / "bench_sin" / "out"
soft = lambda e: -tau * np.log(np.exp(-np.array(e) / tau).sum())
its = {k: np.diff([r["sec"] for r in fs.read_json(B / f"it_{k}" / "history.json")["history"][:2]])[0] for k in ("learned", "classical", "fine")}
D = [(r["it"], r["binary_fom"]) for r in fs.read_json(fs.ROOT / "runs" / "fine_h19d10L16" / "history.json")["history"] if r.get("binary_fom") is not None]
ax = fs.axes_mm(fig, X[2], Y, 42, H)
for b, k, col, ls in ((D, "fine", fs.HOST, "-"), (L16["binary_history"], "learned", fs.OURS, "--"), (C16["binary_history"], "classical", fs.META, "--")):
    b = np.array(b)
    ax.plot((b[:, 0] + 1) * its[k] / 60, b[:, 1], ls, color=col, lw=1.2 if ls == "-" else 0.8)
final = {"fine": [D[-1][1]]}
for r, k, col in ((L16, "learned", fs.OURS), (C16, "classical", fs.META)):
    final[k] = [soft(r["yee20"])] + [soft(fs.read_json(fs.ROOT / "runs_local" / "seeds" / f"h19d10L16_{k}_s{s}" / "verify.json")["yee20"]) for s in (1, 2)]
    ax.plot([350 * its[k] / 60] * 3, final[k], "s", color=col, ms=2.8, mfc=col if k == "learned" else "none", mew=0.7, zorder=4)
ax.plot(350 * its["fine"] / 60, D[-1][1], "s", color=fs.HOST, ms=2.8, zorder=4)
t0, t1 = 350 * its["learned"] / 60, 350 * its["fine"] / 60
ax.annotate("", (t1, 0.83), (t0, 0.83), arrowprops=dict(arrowstyle="<->", lw=0.6, color=fs.INK, shrinkA=0, shrinkB=0, mutation_scale=6))
ax.text(np.sqrt(t0 * t1), 0.845, f"{int(t1 / t0)} times", fontsize=SMALL, ha="center", va="bottom")
ax.text(t0 * 1.35, 0.70, "learned", fontsize=TINY, color=fs.OURS, va="center")
ax.text(t0 * 1.35, 0.615, "classical", fontsize=TINY, color=fs.META, va="center")
ax.text(t1 * 0.17, 0.30, "direct\n20 nm", fontsize=TINY, color=fs.HOST, ha="right", va="center")
ax.set_xscale("log")
ax.set(xlim=(0.6, 1500), ylim=(0, 0.95), ylabel="Soft-minimum objective")
ax.set_xticks([1, 10, 60, 600], ["1 min", "10 min", "1 h", "10 h"])
ax.minorticks_off()
ax.set_xlabel("Design time on one GPU")
fs.letter(fig, X[2] - 9.5, Y + H + 2, "e")
fs.save(fig, "fig5_volumetric")
print("s per iteration", {k: round(float(v), 3) for k, v in its.items()}, "time ratio", round(t1 / t0, 1), "min", round(t0, 1), "h", round(t1 / 60, 2))
print("objective on 20 nm", {k: np.round(v, 4).tolist() for k, v in final.items()}, "predicted", round(L16["binary_history"][-1][1], 4), round(C16["binary_history"][-1][1], 4))

# ---- Supplementary Fig. design
fig = fs.figure(104)
for j, k in enumerate((0, 5, 10, 15)):
    ax = fs.axes_mm(fig, 10 + j * 25.5, 72.5, 24, 24)
    ax.imshow(full[k * zl, c0 - crop:c0 + crop, c0 - crop:c0 + crop], cmap="Blues", vmin=-0.15, vmax=1.15, origin="lower")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"layer {k + 1}", fontsize=SMALL, pad=1.5)
ax = fs.axes_mm(fig, 10, 57.5, 100.5, 11)
ax.imshow(full[:, c0, c0 - crop:c0 + crop], cmap="Blues", vmin=-0.15, vmax=1.15, origin="lower", aspect="auto", extent=(-5.4, 5.4, 0, 1.92))
ax.set_yticks([0, 1.92], ["0", "1.92"])
ax.set_xlabel("$x$ (μm), through the axis", labelpad=1)
ax.set_ylabel("$z$ (μm)", labelpad=1)
fs.letter(fig, 1, 99, "a")

ax = fs.axes_mm(fig, 127, 58.5, 54, 38)
for r, col, name in ((L16, fs.OURS, "learned 60 nm"), (C16, fs.META, "classical 60 nm")):
    ax.plot(r["fom_history"], color=col, lw=0.8, label=name)
    b = np.array(r["binary_history"])
    ax.plot(b[:, 0], b[:, 1], "o", color=col, ms=1.6, mfc="none", mew=0.4)
ax.set(xlabel="Iteration", ylabel="Soft-minimum objective", xlim=(0, 350), ylim=(0, 0.95))
ax.legend(loc="lower right")
fs.letter(fig, 116, 99, "b")

ax = fs.axes_mm(fig, 12, 9.5, 169, 35)
pairs = []
for case in MK:
    for nl in (1, 4, 8, 16):
        a, b = ([r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == arm] for arm in ("learned", "classical"))
        if a and b:
            pairs.append((case, nl, float(np.mean(a[0]["fine"]) - np.mean(b[0]["fine"]))))
ax.bar(range(len(pairs)), [p[2] for p in pairs], 0.62, color=fs.OURS)
ax.set_xticks(range(len(pairs)), [f"{p[1]}" for p in pairs])
ax.set(ylabel="Learned minus classical", ylim=(0, 0.11), xlim=(-0.7, len(pairs) - 0.3))
ax.set_xlabel("Layers", labelpad=1)
for i, p in enumerate(pairs):
    if i == 0 or p[0] != pairs[i - 1][0]:
        ax.text(i - 0.4, 0.102, lb(p[0]), fontsize=SMALL, ha="left", va="center")
        if i:
            ax.axvline(i - 0.5, color=fs.LINE, lw=0.5)
for k in fs.read_json(fs.FIGDATA / "seeds.json")["pairs"]:
    i = next(j for j, p in enumerate(pairs) if p[0] == k["case"] and p[1] == k["layers"])
    ax.plot([i] * len(k["diff"]), k["diff"], "o", color=fs.INK, ms=2.0, mfc="white", mew=0.5, zorder=3)
ax.plot([], [], "o", color=fs.INK, ms=2.0, mfc="white", mew=0.5, label="other random starts")
ax.legend(loc="upper left", bbox_to_anchor=(0.59, 0.88), handletextpad=0.2)
fs.letter(fig, 1, 47, "c")
fs.save(fig, "figS_design")

# ---- Supplementary Fig. focus
fig = fs.figure(96)
x, z = Mp["x"], Mp["z"]
for j, L in enumerate(Mp["lam_nm"]):
    for x0, w, h, data, ext, ylabel in ((13 + j * 18.5, 17, 38, Mp["XZ"][j], (x[0], x[-1], z[0], z[-1]), "$z$ (μm)"),
                                        (97 + j * 28.5, 27, 27, Mp["XY"][j], (x[0], x[-1], x[0], x[-1]), "$y$ (μm)")):
        ax = fs.axes_mm(fig, x0, 52, w, h)
        im = ax.imshow(data, origin="lower", aspect="auto", extent=ext, cmap="magma", vmin=0, vmax=1, interpolation="bilinear")
        ax.set_title(f"{L:.0f} nm", fontsize=SMALL, pad=1.5)
        ax.set_xlabel("$x$ (μm)", labelpad=1)
        if w == 17:
            ax.axhline(float(Mp["f"]), color="white", lw=0.5, ls=":", alpha=0.8)
            ax.set_xticks([-2, 0, 2])
        else:
            ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        if j == 0:
            ax.set_ylabel(ylabel, labelpad=1)
        else:
            ax.set_yticklabels([])
cb = fig.colorbar(im, cax=fs.axes_mm(fig, 68.3, 52, 1.4, 38))
cb.ax.tick_params(labelsize=TINY, length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
cb.set_label("Intensity / ideal focus", fontsize=TINY, labelpad=3)
fs.letter(fig, 1, 92, "a")
fs.letter(fig, 86, 92, "b")

rows = {nl: pick(CASE, nl, "learned")["metrics"] for nl in (1, 4, 8, 16)}
m16, f = rows[16], L16["f"]
lm, dof = np.array(m16["lam_nm"]), np.array(m16["dof_um"])
lam0 = 2 / (1 / 420 + 1 / 670)
PANELS = (("c", "Focal intensity / ideal lens", (0, 1.05), lambda m: m["focal_ratio"]),
          ("d", "Focusing efficiency", (0, 1.0), lambda m: m["efficiency"]),
          ("e", "Spot width / ($\lambda$/2NA)", (0.8, 1.2), lambda m: (np.array(m["fwhm_x"]) + np.array(m["fwhm_y"])) / 2 / np.array(m16["fwhm_limit_um"])),
          ("f", "Focus shift / depth of focus", (-1.6, 1.6), lambda m: (np.array(m["z_peak"]) - f) / dof))
for i, (name, ylabel, ylim, y) in enumerate(PANELS):
    ax = fs.axes_mm(fig, 13 + i * 46, 9, 31, 28)
    for nl, m in rows.items():
        ax.plot(lm, y(m), color=SH[nl], label=layers(nl))
    ax.set(xlabel="Wavelength (nm)", ylabel=ylabel, xlim=(420, 670), ylim=ylim)
    fs.letter(fig, 1 + i * 46, 39, name)
    if name == "c":
        ax.plot(lm, m16["chromatic"], "--", color=fs.META)
        ax.text(462, 0.03, "no correction", fontsize=TINY, color=fs.META, ha="left", va="bottom")
    elif name == "d":
        ax.plot(lm, m16["eff_ideal"], ":", color=fs.INK, lw=0.8, label="ideal lens")
        ax.legend(loc="lower left", fontsize=TINY, ncol=2, columnspacing=0.8, handlelength=1.2)
    elif name == "e":
        ax.axhline(1, color=fs.INK, lw=0.5, ls=":")
    else:
        ax.plot(lm, (f * lam0 / lm - f) / dof, "--", color=fs.META)
        ax.axhspan(-0.5, 0.5, color=fs.GRID, lw=0, zorder=0)
fs.save(fig, "figS_focus")
