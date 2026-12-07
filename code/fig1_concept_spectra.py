"""Fig. 1 (SPECTRA-RCWA schematic style, architectural Panel c):
  (a) 16-layer SiN lens cross-section to scale (real design.pt data).
  (b) Yee cell: exact incidence C vs learned SPD Hodge operators K, N and octant tensor T_o.
  (c) True architectural diagram:
        - Left ("once per run"): 20 nm voxels -> parallel classical Kottke + 3D CNN (Cholesky) -> SPD octant tensors (S, O).
        - Center (HERO STAGE, "60 nm Hodge leapfrog, 1,547 steps"): explicit e <-> h circulation loop showing
          exact incidence C^T and C, prominent learned SPD Hodge K = S K_0 S + O (with stencil visual),
          nonlocal N = N_0, and symmetric passive Lorentz pole loop coupled via M.
        - Right: exit plane -> 51 wavelengths -> objective J.
        - Bottom return path (blue): exact discrete adjoint via reverse reconstruction -> dJ/drho.
  (d) Structural invariants guaranteed for every network output.
  (e) Cost reduction relative to the 20 nm reference grid (real benchmark JSON).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np
import torch

# Paths
ROOT = Path(__file__).resolve().parents[1]
FIGDATA = ROOT / "paper" / "figdata"
OUTDIR = ROOT / "paper" / "manuscript" / "figures"
BN = ROOT / "runs_pod" / "bench_sin" / "out2" / "bench_sin_H3840.json"

# Palette (SPECTRA-RCWA 3-hue discipline)
BLUE = "#1F5FA8"
BLUE_LIGHT = "#A9C3E3"
BLUE_PALE = "#EEF4FB"
RED = "#C8372D"
RED_PALE = "#FBECEB"
GREY = "#4D4D4D"
GREY_MID = "#8C8C8C"
LIGHT = "#BDBDBD"
BG = "#EEF1F4"
K = "black"
LW = 0.6
FONT = 7.0

DIV = LinearSegmentedColormap.from_list("div", [BLUE, "white", RED])
GREY_CM = LinearSegmentedColormap.from_list("grey", ["white", GREY])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT,
    "axes.labelsize": FONT,
    "axes.titlesize": FONT,
    "xtick.labelsize": FONT - 0.3,
    "ytick.labelsize": FONT - 0.3,
    "mathtext.fontset": "cm",
    "axes.linewidth": LW,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": LW,
    "ytick.major.width": LW,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.minor.size": 1.3,
    "ytick.minor.size": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def mix(c, k, to="white"):
    a, b = np.array(to_rgb(c)), np.array(to_rgb(to))
    return tuple(a + k * (b - a))


def arrow(ax, p, q, color=K, lw=LW, scale=5.8, style="-|>", rad=0.0, ls="-", z=6):
    if ls != "-":
        ax.add_patch(FancyArrowPatch(
            p, q, arrowstyle="-", lw=lw, color=color, linestyle=ls,
            shrinkA=0, shrinkB=3, connectionstyle=f"arc3,rad={rad}", zorder=z
        ))
        # solid arrowhead at tip
        p2 = (q[0] - 0.03 * (q[0] - p[0]), q[1] - 0.03 * (q[1] - p[1]))
        ax.add_patch(FancyArrowPatch(
            p2, q, arrowstyle=style, mutation_scale=scale, lw=0,
            color=color, shrinkA=0, shrinkB=0, zorder=z
        ))
        return
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle=style, mutation_scale=scale, lw=lw,
        color=color, shrinkA=0, shrinkB=0,
        connectionstyle=f"arc3,rad={rad}", zorder=z
    ))


def box(ax, x, y, w, h, fc="white", ec=K, lw=LW, ls="-", z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z))


def frame(ax):
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(LW)
        ax.spines[side].set_color(K)
    ax.tick_params(which="both", direction="in", top=True, right=True)


def letter(ax, s, x, y):
    ax.text(x, y, s, fontsize=FONT + 1.2, fontweight="bold", ha="left", va="top", color=K)


def smooth(seed, n, kc=1.8):
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, 1.0 / n)
    kx, ky = np.meshgrid(k, k)
    f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-(kx**2 + ky**2) / kc**2)).real
    return f / (np.abs(f).max() + 1e-12)


def mini_heat(ax, x, y, w, h, f, cmap, vmin, vmax, nx, ny, z=3):
    ax.imshow(f, extent=(x, x + w, y, y + h), cmap=cmap, vmin=vmin, vmax=vmax,
              interpolation="nearest", aspect="auto", zorder=z)
    for k in range(1, nx):
        ax.plot([x + k * w / nx] * 2, [y, y + h], "-", color="#A0A0A0", lw=0.2, zorder=z + 0.3)
    for k in range(1, ny):
        ax.plot([x, x + w], [y + k * h / ny] * 2, "-", color="#A0A0A0", lw=0.2, zorder=z + 0.3)
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=K, lw=0.45, zorder=z + 0.5))


def draw_panel_a(fig, canvas, W, Hfig):
    """Panel (a): 16-layer SiN lens cross-section to scale."""
    ax = fig.add_axes([0.42 / W, 2.48 / Hfig, 1.90 / W, 1.54 / Hfig])

    T = json.loads((FIGDATA / "lens_table.json").read_text(encoding="utf-8"))
    L16 = next(r for r in T if r["case"] == "D10, H 1.92" and r["layers"] == 16 and r["arm"] == "learned")
    q = torch.load(ROOT / "runs_pod" / L16["path"] / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"][0].numpy()
    full = np.concatenate([q[:, :, ::-1], q], 2)
    full = np.concatenate([full[:, ::-1], full], 1)
    n = full.shape[-1]
    ext = n * 0.02 / 2.0
    sl = full[:, n // 2].astype(float)

    H_stack, clad, D, f_len = 1.92, 0.60, L16["D"], L16["f"]
    top = H_stack + clad
    fz = top + f_len

    ax.set_xlim(-6.15, 6.15)
    ax.set_ylim(-1.05, fz + 0.95)
    ax.axhspan(-1.05, top, color=BG, lw=0, zorder=0)
    ax.plot([-6.15, 6.15], [top, top], "-", color=LIGHT, lw=0.4, zorder=0.5)
    ax.imshow(
        np.ma.masked_equal(sl, 0),
        cmap=ListedColormap([BLUE]),
        origin="lower",
        extent=(-ext, ext, 0, H_stack),
        aspect="auto",
        zorder=1,
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    for x0 in (-5.0, -2.8, 0.0, 2.8, 5.0):
        ax.plot([x0, x0], [-1.0, 0.0], color=RED, lw=0.55, zorder=2)
        ax.plot([x0, 0.0], [top, fz], color=RED, lw=0.55, zorder=2)
    ax.plot(0.0, fz, "o", color=RED, ms=2.4, zorder=3)

    ax.annotate("", xy=(-5.0, -0.58), xytext=(5.0, -0.58),
                arrowprops=dict(arrowstyle="<|-|>", mutation_scale=4.5, lw=0.5, color=K, shrinkA=0, shrinkB=0))
    ax.text(0.0, -0.52, r"$D = 10\,\mu\mathrm{m}$", fontsize=FONT - 0.5, ha="center", va="bottom",
            bbox=dict(fc=BG, ec="none", pad=0.35), color=K)
    ax.annotate("", xy=(5.45, 0.0), xytext=(5.45, H_stack),
                arrowprops=dict(arrowstyle="<|-|>", mutation_scale=4.0, lw=0.45, color=K, shrinkA=0, shrinkB=0))
    ax.text(5.65, H_stack / 2, r"$H$", fontsize=FONT - 0.3, ha="left", va="center", color=K)

    ax.text(-5.88, top - 0.32, r"$\mathrm{SiO}_2$", fontsize=FONT - 0.5, va="center", ha="left", color=K)
    ax.text(-5.88, top + 0.48, "air", fontsize=FONT - 0.5, va="center", ha="left", color=K)
    ax.text(0.45, fz + 0.05, "focus", fontsize=FONT - 0.4, va="center", ha="left", color=K)
    ax.text(3.00, top + 2.75, r"$f = 5.1\,\mu\mathrm{m}$" + "\nNA 0.7",
            fontsize=FONT - 0.5, va="center", ha="left", color=K, linespacing=1.15)

    ax.set_xlabel(r"$x$ ($\mu\mathrm{m}$)", labelpad=1.5)
    ax.set_ylabel(r"$z$ ($\mu\mathrm{m}$)", labelpad=1.5)
    ax.set_xticks([-5, -2.5, 0, 2.5, 5])
    ax.set_yticks([0, 2, 4, 6, 8])
    frame(ax)
    letter(canvas, "a", 0.04, 4.14)


def draw_panel_b(canvas):
    """Panel (b): Yee cell with exact incidence C and learned SPD Hodge operators K, N."""
    letter(canvas, "b", 0.04, 2.02)

    canvas.text(1.22, 1.96, r"curl = incidence $C$ (exact on any grid)",
                ha="center", va="top", fontsize=FONT - 0.2, color=K)

    ox, oy = 0.72, 0.68
    a = 0.70
    dx, dy = 0.30, 0.22

    F = [(ox, oy), (ox + a, oy), (ox + a, oy + a), (ox, oy + a)]
    Bk = [(p[0] + dx, p[1] + dy) for p in F]

    for (p, q) in [(Bk[0], Bk[1]), (Bk[0], Bk[3]), (F[0], Bk[0])]:
        canvas.plot([p[0], q[0]], [p[1], q[1]], "--", color=LIGHT, lw=0.5, zorder=2)
    for (p, q) in [(F[0], F[1]), (F[1], F[2]), (F[2], F[3]), (F[3], F[0]),
                   (Bk[1], Bk[2]), (Bk[2], Bk[3]), (F[1], Bk[1]), (F[2], Bk[2]), (F[3], Bk[3])]:
        canvas.plot([p[0], q[0]], [p[1], q[1]], "-", color=GREY, lw=0.6, zorder=3)

    # Shaded 3D octant at node F[1]
    nx, ny = F[1]
    canvas.add_patch(Polygon([(nx, ny), (nx - 0.24, ny), (nx - 0.24, ny + 0.24), (nx, ny + 0.24)],
                             fc=mix(BLUE, 0.78), ec="none", zorder=2.5))
    canvas.add_patch(Polygon([(nx, ny), (nx + 0.12, ny + 0.09), (nx + 0.12, ny + 0.33), (nx, ny + 0.24)],
                             fc=mix(BLUE, 0.65), ec="none", zorder=2.5))
    canvas.add_patch(Polygon([(nx, ny + 0.24), (nx - 0.24, ny + 0.24), (nx - 0.12, ny + 0.33), (nx + 0.12, ny + 0.33)],
                             fc=mix(BLUE, 0.85), ec="none", zorder=2.5))

    vecs = [
        ((-0.38, 0.0), r"$E_x$", (-0.44, -0.09)),
        ((0.0, 0.40), r"$E_z$", (-0.09, 0.46)),
        ((0.19, 0.14), r"$E_y$", (0.30, 0.18)),
    ]
    for (vx, vy), lab, (lx, ly) in vecs:
        arrow(canvas, (nx, ny), (nx + vx, ny + vy), color=BLUE, lw=1.05, scale=6.0, z=6)
        canvas.text(nx + lx, ny + ly, lab, color=K, fontsize=FONT - 0.2, ha="center", va="center", zorder=8)

    canvas.plot([nx], [ny], "o", color=BLUE, ms=3.5, zorder=7)
    canvas.text(nx + 0.08, ny - 0.09, r"octant tensor $T_o$", ha="left", va="top",
                fontsize=FONT - 0.4, color=K)

    # Magnetic face center + red circulation loop
    cx, cy = ox + a / 2 - 0.03, oy + a / 2 + 0.02
    r_c = 0.115
    theta = np.linspace(0.35, 2 * np.pi - 0.35, 60)
    canvas.plot(cx + r_c * np.cos(theta), cy + r_c * np.sin(theta), "-", color=RED, lw=0.65, zorder=5)
    arrow(canvas, (cx + r_c * np.cos(0.45), cy + r_c * np.sin(0.45)),
          (cx + r_c * np.cos(0.25), cy + r_c * np.sin(0.25)), color=RED, lw=0.65, scale=4.5, z=6)
    canvas.text(cx, cy, r"$H$", ha="center", va="center", fontsize=FONT - 0.2, color=RED, zorder=7)

    canvas.plot([0.14, 2.32], [0.43, 0.43], "-", color=LIGHT, lw=0.5)
    canvas.text(1.23, 0.36, r"metric: SPD Hodge $K = SK_0S + O$,  $N = N_0$",
                ha="center", va="top", fontsize=FONT - 0.2, color=K)
    canvas.text(1.23, 0.18, r"$C$ untouched $\Rightarrow$ Gauss laws, energy, adjoint hold",
                ha="center", va="top", fontsize=FONT - 0.45, color=GREY)


def draw_panel_c(canvas):
    """Panel (c): Architectural diagram with two-stage hierarchy:
       Left: once-per-run Metric Assembly (20 nm voxels -> Kottke + 3D CNN -> S, O).
       Center (HERO): 60 nm Hodge Leapfrog cycle (e <-> h via exact C^T, C, prominent learned K = SK_0S+O, N_0, passive poles M).
       Right: broadband exit field (51 wavelengths) -> J.
       Bottom: reverse-reconstruction exact discrete adjoint -> dJ/drho.
    """
    letter(canvas, "c", 2.52, 4.14)

    # =====================================================================
    # 1. LEFT STAGE: ONCE-PER-RUN METRIC ASSEMBLY (x: 2.66 .. 3.68)
    # =====================================================================
    canvas.text(3.17, 4.10, "once per run", ha="center", va="top", fontsize=FONT - 0.4, color=GREY)
    # Dashed light container for metric assembly
    box(canvas, 2.66, 2.26, 1.02, 1.68, fc="white", ec=LIGHT, lw=0.55, ls="--", z=1)

    # Top: 20 nm voxels (compact visual)
    vx, vy, vw, vh = 2.78, 3.30, 0.78, 0.56
    box(canvas, vx, vy, vw, vh, fc="white", ec=K, lw=LW, z=2)
    canvas.text(vx + vw / 2, vy + vh - 0.03, r"20 nm voxels $\rho$", ha="center", va="top", fontsize=FONT - 0.6, color=K, zorder=5)
    vox = (smooth(4, 10, 2.0) > 0).astype(float)
    mini_heat(canvas, vx + 0.15, vy + 0.06, 0.48, 0.30, vox, ListedColormap([BG, BLUE]), 0, 1, 6, 4, z=3)

    # Middle two parallel branches: Kottke (left) + 3D CNN (right)
    # Left branch: Kottke
    kx, ky, kw, kh = 2.71, 2.72, 0.42, 0.40
    box(canvas, kx, ky, kw, kh, fc="white", ec=K, lw=0.5, z=2)
    canvas.text(kx + kw / 2, ky + kh - 0.03, "Kottke", ha="center", va="top", fontsize=FONT - 0.8, color=K, zorder=5)
    sym = 0.5 * (smooth(2, 3, 1.5) + smooth(2, 3, 1.5).T) + 0.8 * np.eye(3)
    mini_heat(canvas, kx + 0.10, ky + 0.05, 0.22, 0.20, sym, GREY_CM, 0, 1.5, 3, 3, z=3)

    # Right branch: 3D CNN
    nx_, ny_, nw, nh = 3.21, 2.72, 0.42, 0.40
    box(canvas, nx_, ny_, nw, nh, fc=BLUE_PALE, ec=BLUE, lw=0.55, z=2)
    canvas.text(nx_ + nw / 2, ny_ + nh - 0.03, "3D CNN", ha="center", va="top", fontsize=FONT - 0.8, color=BLUE, zorder=5)
    for k in range(3):
        canvas.add_patch(Rectangle((nx_ + 0.08 + k * 0.045, ny_ + 0.06 + k * 0.025), 0.15, 0.16,
                                   fc=mix(BLUE, 0.72 - 0.22 * k), ec=K, lw=0.35, zorder=4 + k))

    # Arrows from voxels to Kottke & CNN
    arrow(canvas, (vx + vw * 0.30, vy), (kx + kw / 2, ky + kh + 0.01), color=K, lw=0.55, scale=4.5)
    arrow(canvas, (vx + vw * 0.70, vy), (nx_ + nw / 2, ny_ + nh + 0.01), color=K, lw=0.55, scale=4.5)

    # Bottom: SPD octant tensors T_o -> (S, O, W)
    ox_, oy_, ow, oh = 2.74, 2.33, 0.86, 0.25
    box(canvas, ox_, oy_, ow, oh, fc="white", ec=BLUE, lw=0.6, z=2)
    canvas.text(ox_ + ow / 2, oy_ + oh / 2, r"SPD $T_o \!\rightarrow\! S,\,O,\,W$",
                ha="center", va="center", fontsize=FONT - 0.5, color=K, zorder=5)

    arrow(canvas, (kx + kw / 2, ky), (ox_ + ow * 0.30, oy_ + oh + 0.01), color=K, lw=0.55, scale=4.5)
    arrow(canvas, (nx_ + nw / 2, ny_), (ox_ + ow * 0.70, oy_ + oh + 0.01), color=BLUE, lw=0.55, scale=4.5)

    # =====================================================================
    # 2. CENTER HERO STAGE: 60 nm HODGE LEAPFROG CYCLE (x: 3.82 .. 6.20)
    # =====================================================================
    hx, hy, hw, hh = 3.82, 2.26, 2.38, 1.68
    canvas.text(hx + hw / 2, 4.10, "60 nm Hodge leapfrog  (1,547 time steps, fused CUDA)",
                ha="center", va="top", fontsize=FONT - 0.2, fontweight="bold", color=K)
    box(canvas, hx, hy, hw, hh, fc="white", ec=K, lw=0.75, z=1)

    # --- Top state node: Electric field e^n (edges) ---
    ex, ey, ew, eh = 4.66, 3.60, 0.86, 0.27
    box(canvas, ex, ey, ew, eh, fc=BLUE_PALE, ec=BLUE, lw=0.7, z=3)
    canvas.text(ex + ew / 2, ey + eh / 2, r"edges  $\mathbf{e}^{n+1}$",
                ha="center", va="center", fontsize=FONT - 0.2, color=K, zorder=5)

    # --- Bottom state node: Magnetic field h^{n+1/2} (faces) ---
    mx_, my_, mw_, mh_ = 4.66, 2.34, 0.86, 0.27
    box(canvas, mx_, my_, mw_, mh_, fc=RED_PALE, ec=RED, lw=0.7, z=3)
    canvas.text(mx_ + mw_ / 2, my_ + mh_ / 2, r"faces  $\mathbf{h}^{n+1/2}$",
                ha="center", va="center", fontsize=FONT - 0.2, color=K, zorder=5)

    # --- HERO OPERATOR (Left ascending path): Learned SPD Hodge K = S K_0 S + O ---
    Kbx, Kby, Kbw, Kbh = 3.90, 2.94, 1.02, 0.52
    box(canvas, Kbx, Kby, Kbw, Kbh, fc=BLUE_PALE, ec=BLUE, lw=0.95, z=3)
    canvas.text(Kbx + Kbw / 2, Kby + Kbh - 0.035, r"$\mathbf{K = SK_0S + O}$",
                ha="center", va="top", fontsize=FONT - 0.2, color=K, zorder=5)
    # Signed nonlocal stencil visual inside K box (just like SPECTRA-RCWA fig1a!)
    st_map = smooth(9, 7, 2.2)
    st_map = 0.5 * (st_map + st_map.T)
    mini_heat(canvas, Kbx + 0.06, Kby + 0.055, 0.28, 0.27, st_map, DIV, -1, 1, 7, 7, z=4)
    canvas.text(Kbx + 0.38, Kby + 0.24, "learned SPD", ha="left", va="center", fontsize=FONT - 0.85, color=BLUE, zorder=5)
    canvas.text(Kbx + 0.38, Kby + 0.11, "nonlocal metric", ha="left", va="center", fontsize=FONT - 0.85, color=GREY, zorder=5)

    # Feed from Metric Assembly (S, O, W) straight into K box!
    arrow(canvas, (ox_ + ow, oy_ + oh / 2), (Kbx - 0.01, Kby + 0.14), color=BLUE, lw=0.85, scale=5.5, rad=0.14)

    # --- Exact incidence C^T badge (bottom-left ascending) ---
    ct_x, ct_y, ct_w, ct_h = 3.96, 2.55, 0.44, 0.22
    box(canvas, ct_x, ct_y, ct_w, ct_h, fc="#F5F5F5", ec=GREY, lw=0.55, z=3)
    canvas.text(ct_x + ct_w / 2, ct_y + ct_h / 2, r"exact $C^\top$", ha="center", va="center", fontsize=FONT - 0.6, color=K, zorder=5)

    # --- Passive Lorentz poles loop (middle-left, coupled via M into K) ---
    pl_x, pl_y, pl_w, pl_h = 5.04, 2.98, 0.48, 0.42
    box(canvas, pl_x, pl_y, pl_w, pl_h, fc="white", ec=GREY, lw=0.55, z=3)
    canvas.text(pl_x + pl_w / 2, pl_y + pl_h - 0.04, "Lorentz", ha="center", va="top", fontsize=FONT - 0.75, color=K, zorder=5)
    canvas.text(pl_x + pl_w / 2, pl_y + 0.20, r"poles $\mathbf{j}_q$", ha="center", va="center", fontsize=FONT - 0.65, color=K, zorder=5)
    canvas.text(pl_x + pl_w / 2, pl_y + 0.06, r"passive $M$", ha="center", va="bottom", fontsize=FONT - 0.85, color=GREY, zorder=5)
    # Symmetric two-way coupling M between poles and K
    arrow(canvas, (pl_x - 0.01, pl_y + pl_h / 2), (Kbx + Kbw + 0.01, pl_y + pl_h / 2),
          color=GREY, lw=0.6, scale=4.2, style="<|-|>")

    # --- Right descending path: Exact incidence C -> Nonlocal magnetic Hodge N = N_0 ---
    c_x, c_y, c_w, c_h = 5.64, 3.24, 0.46, 0.22
    box(canvas, c_x, c_y, c_w, c_h, fc="#F5F5F5", ec=GREY, lw=0.55, z=3)
    canvas.text(c_x + c_w / 2, c_y + c_h / 2, r"exact $C$", ha="center", va="center", fontsize=FONT - 0.6, color=K, zorder=5)

    nb_x, nb_y, nb_w, nb_h = 5.60, 2.70, 0.54, 0.36
    box(canvas, nb_x, nb_y, nb_w, nb_h, fc="white", ec=K, lw=0.65, z=3)
    canvas.text(nb_x + nb_w / 2, nb_y + nb_h - 0.04, r"$\mathbf{N = N_0}$", ha="center", va="top", fontsize=FONT - 0.4, color=K, zorder=5)
    canvas.text(nb_x + nb_w / 2, nb_y + 0.06, "nonlocal", ha="center", va="bottom", fontsize=FONT - 0.8, color=GREY, zorder=5)

    # --- Loop circulation arrows (clear, bold, unmistakable Hodge leapfrog cycle!) ---
    # h -> C^T -> K -> e
    arrow(canvas, (mx_, my_ + mh_ / 2), (ct_x + ct_w / 2, ct_y - 0.01), color=K, lw=0.75, scale=5.2, rad=-0.22)
    arrow(canvas, (ct_x + ct_w / 2, ct_y + ct_h + 0.01), (ct_x + ct_w / 2, Kby - 0.01), color=K, lw=0.75, scale=5.2)
    arrow(canvas, (Kbx + Kbw * 0.48, Kby + Kbh + 0.01), (ex - 0.01, ey + eh / 2), color=BLUE, lw=0.85, scale=5.5, rad=-0.22)
    # e -> C -> N_0 -> h
    arrow(canvas, (ex + ew + 0.01, ey + eh / 2), (c_x + c_w / 2, c_y + c_h + 0.01), color=K, lw=0.75, scale=5.2, rad=-0.22)
    arrow(canvas, (c_x + c_w / 2, c_y - 0.01), (nb_x + nb_w / 2, nb_y + nb_h + 0.01), color=K, lw=0.75, scale=5.2)
    arrow(canvas, (nb_x + nb_w / 2, nb_y - 0.01), (mx_ + mw_ + 0.01, my_ + mh_ / 2), color=K, lw=0.75, scale=5.2, rad=-0.22)

    # =====================================================================
    # 3. RIGHT STAGE: BROADBAND EXIT FIELD & OBJECTIVE J (x: 6.32 .. 6.96)
    # =====================================================================
    rx, ry, rw, rh = 6.32, 2.52, 0.64, 1.18
    box(canvas, rx, ry, rw, rh, fc="white", ec=K, lw=LW, z=2)
    canvas.text(rx + rw / 2, ry + rh - 0.05, "exit field", ha="center", va="top", fontsize=FONT - 0.4, color=K, zorder=5)
    canvas.text(rx + rw / 2, ry + rh - 0.21, r"focus, $J$", ha="center", va="top", fontsize=FONT - 0.4, color=K, zorder=5)

    # Mini broadband spectrum inside exit box
    fx, fy, fw, fh = rx + 0.07, ry + 0.28, rw - 0.14, 0.46
    canvas.add_patch(Rectangle((fx, fy), fw, fh, fc="white", ec=K, lw=0.45, zorder=3))
    wl = np.linspace(0, 1, 40)
    spec = 0.72 + 0.12 * np.sin(4.5 * wl) + 0.05 * np.cos(11 * wl)
    canvas.plot(fx + 0.03 + (fw - 0.06) * wl, fy + 0.04 + (fh - 0.08) * spec, "-", color=BLUE, lw=0.9, zorder=4)
    canvas.plot([fx + 0.03, fx + fw - 0.03], [fy + 0.04 + (fh - 0.08) * 0.78] * 2, ":", color=RED, lw=0.5, zorder=3.8)
    canvas.text(rx + rw / 2, ry + 0.06, "51 $\\lambda$\n1 run", ha="center", va="bottom",
                fontsize=FONT - 0.7, color=GREY, linespacing=1.05, zorder=5)

    # Arrow from leapfrog box to exit field box
    arrow(canvas, (hx + hw + 0.01, ry + rh * 0.55), (rx - 0.01, ry + rh * 0.55), color=K, lw=0.75, scale=5.5)

    # =====================================================================
    # 4. BOTTOM RETURN PATH: EXACT DISCRETE ADJOINT (BLUE)
    # =====================================================================
    ya = 2.02
    # Clean orthogonal blue return path from exit field J back to 20 nm voxels (via reverse reconstruction)
    canvas.plot([rx + rw / 2, rx + rw / 2], [ry, ya], "-", color=BLUE, lw=0.85, zorder=5)
    canvas.plot([rx + rw / 2, 3.17], [ya, ya], "-", color=BLUE, lw=0.85, zorder=5)
    arrow(canvas, (3.17, ya), (3.17, 2.25), color=BLUE, lw=0.85, scale=5.5)
    # Small upward tick into leapfrog to indicate reverse time-stepping
    arrow(canvas, (hx + hw / 2, ya), (hx + hw / 2, hy - 0.01), color=BLUE, lw=0.75, scale=4.8)

    canvas.text(4.88, ya - 0.05,
                r"exact discrete adjoint (reverse reconstruction): $\mathbf{e},\,\mathbf{h}$ rebuilt backwards $\Rightarrow \partial J/\partial\rho$ for every voxel",
                ha="center", va="top", fontsize=FONT - 0.35, color=BLUE)


def draw_panel_d(canvas):
    """Panel (d): Crisp square table of invariants preserved for every network output."""
    letter(canvas, "d", 2.52, 1.72)

    bx, by, bw, bh = 2.66, 0.14, 2.34, 1.48
    canvas.add_patch(Rectangle((bx, by), bw, bh, fc="white", ec=K, lw=LW, zorder=2))

    hy = by + bh - 0.23
    canvas.text(bx + bw / 2, by + bh - 0.115, "preserved for every network output",
                ha="center", va="center", fontsize=FONT - 0.2, fontweight="bold", color=K, zorder=4)
    canvas.plot([bx, bx + bw], [hy, hy], "-", color=K, lw=0.5, zorder=4)

    rows = [
        (r"$DC = 0$", "discrete Gauss laws hold exactly"),
        (r"$\Delta\mathcal{E} = 0$", "lossless interior energy conserved"),
        (r"$\rho_{\mathrm{CFL}} = 0.784$", "stability certificate (held-out stacks)"),
        (r"$t \leftrightarrow -t$", "time-reversible, exact adjoint"),
        (r"$M = M^\top$", "Lorentz poles remain passive"),
    ]
    row_h = (hy - by) / len(rows)
    for i, (sym, desc) in enumerate(rows):
        yc = hy - (i + 0.5) * row_h
        if i > 0:
            yl = hy - i * row_h
            canvas.plot([bx + 0.05, bx + bw - 0.05], [yl, yl], "-", color="#E2E2E2", lw=0.4, zorder=3)
        canvas.text(bx + 0.09, yc, sym, ha="left", va="center", fontsize=FONT - 0.5, color=BLUE, zorder=5)
        canvas.text(bx + 0.82, yc, desc, ha="left", va="center", fontsize=FONT - 0.5, color=K, zorder=5)


def draw_panel_e(fig, canvas, W, Hfig):
    """Panel (e): Cost relative to the 20 nm reference grid."""
    letter(canvas, "e", 5.10, 1.72)

    ax = fig.add_axes([5.70 / W, 0.40 / Hfig, 1.24 / W, 1.22 / Hfig])
    b = json.loads(BN.read_text(encoding="utf-8"))["rows"][0]
    cells = b["yee20_cells"] / b["cells60"]
    steps = b["yee20_steps"] / b["steps60"]
    vals = [
        ("cells", 1.0 / cells, "#D0D4DA"),
        ("time steps", 1.0 / steps, "#D0D4DA"),
        ("cell updates", 1.0 / (cells * steps), BLUE_LIGHT),
        ("measured\nforward", b["learned60_forward_s"] / b["yee20_forward_s"], BLUE),
        ("measured\ngradient", b["learned60_gradient_s"] / b["yee20_gradient_s"], BLUE),
    ]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, [v for _, v, _ in vals], height=0.58,
            color=[c for _, _, c in vals], edgecolor=K, linewidth=0.4, zorder=3)
    for yi, (_, v, _) in zip(y, vals):
        ax.text(v * 1.35, yi, f"1/{1.0 / v:.3g}", va="center", ha="left",
                fontsize=FONT - 0.6, color=K, zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(0.004, 6.5)
    ax.set_xticks([1e-2, 1e-1, 1e0])
    ax.set_yticks(y)
    ax.set_yticklabels([t for t, _, _ in vals], fontsize=FONT - 0.6)
    ax.set_xlabel("relative to 20 nm grid", fontsize=FONT - 0.3, labelpad=2)
    ax.axvline(1.0, color=LIGHT, lw=0.45, ls=":", zorder=1)
    frame(ax)


def main():
    W, Hfig = 7.0, 4.22
    fig = plt.figure(figsize=(W, Hfig))
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, W)
    canvas.set_ylim(0, Hfig)
    canvas.axis("off")

    draw_panel_a(fig, canvas, W, Hfig)
    draw_panel_b(canvas)
    draw_panel_c(canvas)
    draw_panel_d(canvas)
    draw_panel_e(fig, canvas, W, Hfig)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "fig1_concept_spectra.pdf")
    fig.savefig(OUTDIR / "fig1_concept_spectra.png", dpi=300)
    plt.close(fig)
    print("Saved:", OUTDIR / "fig1_concept_spectra.pdf")


if __name__ == "__main__":
    main()
