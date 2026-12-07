"""Fig. 7: volumetric TiO2 lenses designed on the learned 60 nm grid. Top row, D = 20 um (f = 30 um): (a) fill fraction
of the binary layout over its 1.2 um height with a magnified region, (b) objective history, (c, d) focal efficiency per
wavelength predicted by the 60 nm model and recomputed with the 20 nm grid, for the learned and the classical-model
design. Bottom row, D = 8 um (f = 12 um): (e) layout, (f) prediction against the 20 and 10 nm grids and their converged
Richardson combination, (g) objective history with the ideal-lens level. usage: python fig7_lens.py"""
import matplotlib
import numpy as np

import figstyle as fs

fs.apply()
R = fs.PODRUNS / "runs"
D, DC, D8 = R / "lens_tio2_d20", R / "lens_tio2_d20_classical", fs.ROOT / "runs_pod" / "lens_tio2_d8"
LAM = [420, 450, 470, 510, 540, 570, 600, 635, 670]

fig = fs.figure(122)
yt, yb, h = 70, 11, 40


def layout(ax, d, ticks, inset=None):
    rho = fs.read_npy(d / "rho_binary.npy").astype(np.float32)
    n = rho.shape[-1]
    L = n * 0.02
    ax.imshow(rho.mean(0), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=(-L / 2, L / 2, -L / 2, L / 2))
    ax.set_xlabel("$x$ (µm)")
    ax.set_ylabel("$y$ (µm)")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    if inset is not None:
        ins = fs.axes_mm(fig, *inset)
        c0, w = int(n * 0.62), int(1.6 / 0.02)
        ins.imshow(rho[rho.shape[0] // 2, c0:c0 + w, c0:c0 + w], cmap="Greys", vmin=0, vmax=1, origin="lower")
        ins.set_xticks([])
        ins.set_yticks([])
        ins.set_title("1.6 µm, mid-height", fontsize=fs.FS["tiny"], pad=1.5)
        ax.add_patch(matplotlib.patches.Rectangle(((c0 - n / 2) * 0.02, (c0 - n / 2) * 0.02), 1.6, 1.6,
                                                  fill=False, ec=fs.ERR, lw=0.6))


def history(ax, d, ideal=False):
    H = fs.read_json(d / "history.json")
    it = [r["it"] for r in H["history"]]
    pl = np.array([r["per_lambda"] for r in H["history"]])
    for j, lam in enumerate(LAM):
        ax.plot(it, pl[:, j], color=fs.wl_color(lam), lw=0.6)
    ax.plot(it, [r["fom"] for r in H["history"]], color=fs.INK, lw=1.2, label="soft minimum")
    if ideal:
        ax.axhline(1.0, color=fs.ERR, lw=0.6, ls="--")
        ax.text(3, 1.03, "ideal lens", fontsize=fs.FS["tiny"], color=fs.ERR)
        ax.axhline(min(H["binary_pred"]), color=fs.OURS, lw=0.7, ls=":")
        ax.text(148, min(H["binary_pred"]) - 0.08, "binary layout, worst wavelength", fontsize=fs.FS["tiny"],
                color=fs.OURS, ha="right")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Focal efficiency (60 nm model)")
    ax.set_ylim(0, 1.25)


def verify_panel(ax, d, title):
    H, V = fs.read_json(d / "history.json"), fs.read_json(d / "verify.json")
    x = np.arange(len(LAM))
    ax.bar(x - 0.2, H["binary_pred"], 0.4, color=fs.OURS, label="learned 60 nm")
    ax.bar(x + 0.2, V["yee20"], 0.4, color=fs.HOST, label="Yee 20 nm")
    ax.set_xticks(x, [str(v) for v in LAM], fontsize=fs.FS["tiny"], rotation=90)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=fs.FS["small"], pad=2)
    ax.legend(loc="upper left", fontsize=fs.FS["tiny"])


# ---- top row: D = 20 um
ax = fs.axes_mm(fig, 13, yt, 38, 38)
layout(ax, D, [-10, 0, 10], inset=(53, yt + 20, 17, 17))
fs.letter(fig, 1, yt + h + 4, "a", "$D$ = 20 µm")
ax = fs.axes_mm(fig, 84, yt, 34, h)
history(ax, D)
ax.legend(loc="lower right")
fs.letter(fig, 74, yt + h + 4, "b")
ax = fs.axes_mm(fig, 130, yt, 24, h)
verify_panel(ax, D, "learned design")
ax.set_ylabel("Focal efficiency")
fs.letter(fig, 122, yt + h + 4, "c")
ax = fs.axes_mm(fig, 157, yt, 24, h)
verify_panel(ax, DC, "classical design")
ax.tick_params(labelleft=False)
fs.letter(fig, 154, yt + h + 4, "d")

# ---- bottom row: D = 8 um, converged check
ax = fs.axes_mm(fig, 13, yb, 38, 38)
layout(ax, D8, [-4, 0, 4])
fs.letter(fig, 1, yb + h + 4, "e", "$D$ = 8 µm")
ax = fs.axes_mm(fig, 72, yb, 50, h)
H8, V8 = fs.read_json(D8 / "history.json"), fs.read_json(D8 / "verify.json")
for y, lab, col, mk, ls in ((H8["binary_pred"], "learned 60 nm (design model)", fs.OURS, "o", "-"),
                            (V8["yee20"], "Yee 20 nm", fs.HOST, "s", ":"),
                            (V8["yee10"], "Yee 10 nm", fs.REF, "^", ":"),
                            (V8["richardson_20_10"], "Richardson 20/10 nm (converged)", fs.INK, "D", "-")):
    ax.plot(LAM, y, ls, marker=mk, color=col, ms=3.0, lw=1.0, label=lab)
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Focal efficiency of the binary layout")
ax.set_ylim(0, 0.8)
ax.legend(loc="lower right", fontsize=fs.FS["tiny"])
fs.letter(fig, 62, yb + h + 4, "f")
ax = fs.axes_mm(fig, 140, yb, 41, h)
history(ax, D8, ideal=True)
fs.letter(fig, 130, yb + h + 4, "g")
fs.save(fig, "fig7_lens")
