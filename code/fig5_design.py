"""Fig. 5: designs made on the learned grid keep their predicted performance on the fine grid. (a) Layout of the 16-layer lens
(D = 10 um, H = 1.92 um, learned). (b) Objective during the optimization for the two 60 nm models and the direct 20 nm design.
(c) Predicted and fine-grid focal intensity per wavelength. (d) Prediction against the fine grid for every design.
(e) Difference on the fine grid between the learned and the classical design of every condition, with the seed repeats.
usage: python fig5_design.py"""
import json
from pathlib import Path

import numpy as np
import torch

import figstyle as fs

fs.apply()
T = fs.read_json(fs.FIGDATA / "lens_table.json")
pick = lambda case, nl, arm: next(r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == arm)
L16, C16 = pick("D10, H 1.92", 16, "learned"), pick("D10, H 1.92", 16, "classical")
lam = np.arange(420, 671, 5)
fig = fs.figure(104)

# (a) layout: four layers and a cross-section
q = torch.load(fs.ROOT / "runs_pod" / L16["path"] / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"][0].numpy()   # (Z, Lq, Lq)
full = np.concatenate([q[:, :, ::-1], q], 2)
full = np.concatenate([full[:, ::-1], full], 1)
Z, n = full.shape[0], full.shape[-1]
zl = Z // 16
ext = n * 0.02 / 2
crop = int((5.4 / 0.02))
c0 = n // 2
for j, k in enumerate((0, 5, 10, 15)):
    ax = fs.axes_mm(fig, 10 + j * 19.5, 73.5, 18.5, 18.5)
    ax.imshow(full[k * zl, c0 - crop:c0 + crop, c0 - crop:c0 + crop], cmap="Blues", vmin=-0.15, vmax=1.15, origin="lower", extent=(-5.4, 5.4, -5.4, 5.4))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f"layer {k + 1}", fontsize=fs.FS["small"], pad=1.5)
ax = fs.axes_mm(fig, 10, 58.5, 76.5, 11)
sl = full[:, c0, c0 - crop:c0 + crop]
ax.imshow(sl, cmap="Blues", vmin=-0.15, vmax=1.15, origin="lower", aspect="auto", extent=(-5.4, 5.4, 0, 1.92))
ax.set_yticks([0, 1.92], ["0", "1.92"])
ax.set_xlabel("$x$ (μm), through the axis", labelpad=1)
ax.set_ylabel("$z$ (μm)", labelpad=1)
fs.letter(fig, 1, 96, "a")

# (b) history
ax = fs.axes_mm(fig, 103, 58.5, 34, 35)
for r, col, lab in ((L16, fs.OURS, "learned 60 nm"), (C16, fs.META, "classical 60 nm")):
    ax.plot(r["fom_history"], color=col, lw=0.8, label=lab)
    b = np.array(r["binary_history"])
    ax.plot(b[:, 0], b[:, 1], "o", color=col, ms=1.6, mfc="none", mew=0.4)
fine = fs.ROOT / "runs_pod" / "fine_baseline" / "history.json"
if fine.exists():
    h = fs.read_json(fine)
    ax.plot([e["fom"] for e in h["history"]], color=fs.HOST, lw=0.8, label="direct 20 nm")
    b = [(e["it"], e["binary_fom"]) for e in h["history"] if e["binary_fom"] is not None]
    ax.plot(*zip(*b), "o", color=fs.HOST, ms=1.6, mfc="none", mew=0.4)
ax.set(xlabel="Iteration", ylabel="Soft-minimum objective", xlim=(0, 350), ylim=(0, 0.95))
ax.legend(loc="lower right")
fs.letter(fig, 92, 96, "b")

# (c) per wavelength
ax = fs.axes_mm(fig, 147, 58.5, 34, 35)
ax.plot(lam, L16["model"], "--", color=fs.OURS, lw=0.8)
ax.plot(lam, L16["fine"], "-", color=fs.OURS)
ax.plot(lam, C16["model"], "--", color=fs.META, lw=0.8)
ax.plot(lam, C16["fine"], "-", color=fs.META)
ax.plot([], [], "--", color=fs.MUTED, lw=0.8, label="predicted by the model")
ax.plot([], [], "-", color=fs.MUTED, label="fine grid")
ax.set(xlabel="Wavelength (nm)", ylabel="Focal intensity / ideal lens", xlim=(420, 670), ylim=(0.5, 1.0))
ax.legend(loc="upper left")
fs.letter(fig, 138, 96, "c")

# (d) prediction against fine grid
ax = fs.axes_mm(fig, 10, 9.5, 37, 35)
ax.plot([0, 0.95], [0, 0.95], color=fs.MUTED, lw=0.5)
MK = {"D10, H 3.84": "o", "D10, H 1.92": "s", "D20, H 3.84": "^", "D25, H 3.84": "D", "D30, H 3.84": "v"}
for r in T:
    col = fs.OURS if r["arm"] == "learned" else fs.META
    ax.plot(np.mean(r["model"]), np.mean(r["fine"]), MK[r["case"]], color=col, ms=2.8, mfc=col if r["arm"] == "learned" else "none", mew=0.6)
for c, m in MK.items():
    ax.plot([], [], m, color=fs.MUTED, ms=2.8, label=c.replace(", H ", ", $H$=") + " μm".replace(" μm", ""))
ax.set(xlabel="Predicted by the design model", ylabel="Fine grid", xlim=(0, 0.95), ylim=(0, 0.95))
ax.legend(loc="upper left", fontsize=fs.FS["tiny"], handletextpad=0.1, labelspacing=0.15)
fs.letter(fig, 1, 47.5, "d")

# (e) learned minus classical on the fine grid
ax = fs.axes_mm(fig, 60, 9.5, 121, 35)
pairs = []
for case in MK:
    for nl in (1, 4, 8, 16):
        a = [r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == "learned"]
        b = [r for r in T if r["case"] == case and r["layers"] == nl and r["arm"] == "classical"]
        if a and b:
            pairs.append((case, nl, float(np.mean(a[0]["fine"]) - np.mean(b[0]["fine"]))))
x = np.arange(len(pairs))
ax.bar(x, [p[2] for p in pairs], 0.62, color=fs.OURS)
ax.set_xticks(x, [f"{p[1]}" for p in pairs])
ax.axhline(0, color=fs.INK, lw=0.5)
ax.set(ylabel="Learned minus classical", ylim=(0, 0.11), xlim=(-0.7, len(pairs) - 0.3))
ax.set_xlabel("Layers", labelpad=1)
prev = None
for i, p in enumerate(pairs):
    if p[0] != prev:
        ax.text(i - 0.35, 0.102, p[0].replace(", H ", ", $H$="), fontsize=fs.FS["small"], ha="left", va="center")
        if i:
            ax.axvline(i - 0.5, color=fs.LINE, lw=0.5)
        prev = p[0]
S = fs.ROOT / "paper" / "figdata" / "seeds.json"
if S.exists():
    s = fs.read_json(S)
    for k in s["pairs"]:
        i = next(j for j, p in enumerate(pairs) if p[0] == k["case"] and p[1] == k["layers"])
        ax.plot([i] * len(k["diff"]), k["diff"], "o", color=fs.INK, ms=2.0, mfc="white", mew=0.5, zorder=3)
    ax.plot([], [], "o", color=fs.INK, ms=2.0, mfc="white", mew=0.5, label="other seeds")
    ax.legend(loc="upper left", bbox_to_anchor=(0.59, 0.88), handletextpad=0.2)
fs.letter(fig, 51, 47.5, "e")
fs.save(fig, "fig5_design")
