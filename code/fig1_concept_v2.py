"""Fig. 1 (v2): Full conceptual & architectural schematic in SPECTRA-RCWA visual style,
incorporating explicit Hodge leapfrog cycle, edge-level K = S K_0 S + O stencil action,
and 20 nm voxel -> 3D CNN (Cholesky) -> 60 nm anisotropic SPD tensor ellipsoids.

Panels:
  (a) 16-layer SiN lens cross-section to scale (real design.pt).
  (b) One leapfrog step: exact discrete curls (C, C^T with circulation icons) vs Hodge operators (N_0, learned K, passive M).
  (c) Action of Hodge K = S K_0 S + O on a single grid edge (self S, same-axis 25-pt K_0, orthogonal octant O).
  (d) Structure-preserving 3D CNN closure: 20 nm voxels (3x3 subgrid per 60 nm cell) -> Kottke + 4 ResBlocks ->
      Cholesky SPD tensor ellipsoids on the 60 nm grid + guaranteed physical invariants strip.
  (e) Cost relative to the 20 nm reference grid (real benchmark JSON).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
import numpy as np
import torch

# Paths
ROOT = Path(__file__).resolve().parents[1]
FIGDATA = ROOT / "paper" / "figdata"
OUTDIR = ROOT / "paper" / "manuscript" / "figures"
BN = ROOT / "runs_pod" / "bench_sin" / "out2" / "bench_sin_H3840.json"

# Restrained scientific palette (SPECTRA-RCWA base + teal for orthogonal O / ellipsoids)
BLUE = "#1F5FA8"
BLUE_LIGHT = "#7AA8D8"
BLUE_PALE = "#EEF4FB"
RED = "#C8372D"
RED_PALE = "#FBECEB"
TEAL = "#1B7F5C"
TEAL_PALE = "#EAF5F0"
GREY = "#4D4D4D"
GREY_MID = "#8C8C8C"
LIGHT = "#C5C8CE"
BG = "#EEF1F4"
K = "black"
LW = 0.6
FONT = 7.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT,
    "axes.labelsize": FONT,
    "axes.titlesize": FONT,
    "xtick.labelsize": FONT - 0.4,
    "ytick.labelsize": FONT - 0.4,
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


def arrow(ax, p, q, color=K, lw=LW, scale=5.5, style="-|>", rad=0.0, z=6):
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
    ax.text(x, y, s, fontsize=FONT + 1.3, fontweight="bold", ha="left", va="top", color=K)


# =========================================================================
# PANEL (a): 16-layer SiN volumetric lens to scale
# =========================================================================
def draw_panel_a(fig, canvas, W, Hfig):
    letter(canvas, "a", 0.04, 4.38)
    ax = fig.add_axes([0.40 / W, 2.70 / Hfig, 1.82 / W, 1.56 / Hfig])

    T = json.loads((FIGDATA / "lens_table.json").read_text(encoding="utf-8"))
    L16 = next(r for r in T if r["case"] == "D10, H 1.92" and r["layers"] == 16 and r["arm"] == "learned")
    q = torch.load(ROOT / "runs_pod" / L16["path"] / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"][0].numpy()
    full = np.concatenate([q[:, :, ::-1], q], 2)
    full = np.concatenate([full[:, ::-1], full], 1)
    n = full.shape[-1]
    ext = n * 0.02 / 2.0
    sl = full[:, n // 2].astype(float)

    H_stack, clad, f_len = 1.92, 0.60, L16["f"]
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
                arrowprops=dict(arrowstyle="<|-|>", mutation_scale=4.2, lw=0.5, color=K, shrinkA=0, shrinkB=0))
    ax.text(0.0, -0.50, r"$D = 10\,\mu\mathrm{m}$", fontsize=FONT - 0.6, ha="center", va="bottom",
            bbox=dict(fc=BG, ec="none", pad=0.3), color=K)
    ax.annotate("", xy=(5.42, 0.0), xytext=(5.42, H_stack),
                arrowprops=dict(arrowstyle="<|-|>", mutation_scale=3.8, lw=0.45, color=K, shrinkA=0, shrinkB=0))
    ax.text(5.60, H_stack / 2, r"$H$", fontsize=FONT - 0.4, ha="left", va="center", color=K)

    ax.text(-5.88, top - 0.32, r"$\mathrm{SiO}_2$", fontsize=FONT - 0.6, va="center", ha="left", color=K)
    ax.text(-5.88, top + 0.48, "air", fontsize=FONT - 0.6, va="center", ha="left", color=K)
    ax.text(0.45, fz + 0.05, "focus", fontsize=FONT - 0.5, va="center", ha="left", color=K)
    ax.text(2.85, top + 2.75, r"$f = 5.1\,\mu\mathrm{m}$" + "\nNA 0.7",
            fontsize=FONT - 0.6, va="center", ha="left", color=K, linespacing=1.15)

    ax.set_xlabel(r"$x$ ($\mu\mathrm{m}$)", labelpad=1.5)
    ax.set_ylabel(r"$z$ ($\mu\mathrm{m}$)", labelpad=1.5)
    ax.set_xticks([-5, -2.5, 0, 2.5, 5])
    ax.set_yticks([0, 2, 4, 6, 8])
    frame(ax)


# =========================================================================
# PANEL (b): One leapfrog step: exact curl C, C^T vs Hodge K, N
# =========================================================================
def draw_panel_b(canvas):
    letter(canvas, "b", 2.38, 4.38)
    cx = 3.72
    canvas.text(cx, 4.36, "one step: curls are exact, only Hodge is approximate",
                ha="center", va="top", fontsize=FONT - 0.3, fontweight="bold", color=K)

    # Top curl icon (4 E edges around one H face)
    ix, iy, isz = 2.62, 3.94, 0.20
    arrow(canvas, (ix, iy), (ix + isz, iy), color=BLUE, lw=0.75, scale=4.0)
    arrow(canvas, (ix + isz, iy), (ix + isz, iy + isz), color=BLUE, lw=0.75, scale=4.0)
    arrow(canvas, (ix + isz, iy + isz), (ix, iy + isz), color=BLUE, lw=0.75, scale=4.0)
    arrow(canvas, (ix, iy + isz), (ix, iy), color=BLUE, lw=0.75, scale=4.0)
    canvas.plot([ix + isz / 2], [iy + isz / 2], "o", color=RED, ms=2.4, zorder=6)
    canvas.text(ix + isz + 0.08, iy + isz / 2,
                r"curl $C$: $\pm 1$ sum of 4 face edges (exact on any grid)",
                ha="left", va="center", fontsize=FONT - 0.65, color=GREY)

    # 4 nodes of the leapfrog cycle (generous vertical gap for non-overlapping labels)
    nw, nh = 0.88, 0.34
    xl, xr = 2.54, 3.92
    yt, yb = 3.48, 2.66

    # Top-left: e (edges)
    box(canvas, xl, yt, nw, nh, fc=BLUE_PALE, ec=BLUE, lw=0.75, z=3)
    canvas.text(xl + nw / 2, yt + nh * 0.67, r"$\mathbf{e}$", ha="center", va="center", fontsize=FONT + 0.2, color=K, zorder=5)
    canvas.text(xl + nw / 2, yt + nh * 0.24, "edge E-field", ha="center", va="center", fontsize=FONT - 0.8, color=GREY, zorder=5)

    # Top-right: Ce (face circulation)
    box(canvas, xr, yt, nw, nh, fc="#F6F6F4", ec=GREY, lw=0.6, z=3)
    canvas.text(xr + nw / 2, yt + nh * 0.67, r"$C\mathbf{e}$", ha="center", va="center", fontsize=FONT + 0.1, color=K, zorder=5)
    canvas.text(xr + nw / 2, yt + nh * 0.24, "face circulation", ha="center", va="center", fontsize=FONT - 0.8, color=GREY, zorder=5)

    # Bottom-right: h (faces)
    box(canvas, xr, yb, nw, nh, fc=RED_PALE, ec=RED, lw=0.75, z=3)
    canvas.text(xr + nw / 2, yb + nh * 0.67, r"$\mathbf{h}$", ha="center", va="center", fontsize=FONT + 0.2, color=K, zorder=5)
    canvas.text(xr + nw / 2, yb + nh * 0.24, "face H-field", ha="center", va="center", fontsize=FONT - 0.8, color=GREY, zorder=5)

    # Bottom-left: C^T h (edge circulation)
    box(canvas, xl, yb, nw, nh, fc="#F6F6F4", ec=GREY, lw=0.6, z=3)
    canvas.text(xl + nw / 2, yb + nh * 0.67, r"$C^\top\mathbf{h} - M\mathbf{j}$", ha="center", va="center", fontsize=FONT - 0.1, color=K, zorder=5)
    canvas.text(xl + nw / 2, yb + nh * 0.24, "edge curl + poles", ha="center", va="center", fontsize=FONT - 0.8, color=GREY, zorder=5)

    # Top arrow: e -> Ce (exact C)
    arrow(canvas, (xl + nw + 0.02, yt + nh / 2), (xr - 0.02, yt + nh / 2), color=K, lw=0.75, scale=5.2)
    canvas.text((xl + nw + xr) / 2, yt + nh / 2 + 0.035, r"$C$", ha="center", va="bottom", fontsize=FONT - 0.1, color=K)

    # Right arrow: Ce -> h (Hodge N_0, fixed) -- label placed in LOWER half of gap
    arrow(canvas, (xr + nw / 2, yt - 0.015), (xr + nw / 2, yb + nh + 0.015), color=K, lw=0.75, scale=5.2)
    canvas.text(xr + nw / 2 - 0.06, yb + nh + 0.18, r"Hodge $N_0$ (fixed)", ha="right", va="center", fontsize=FONT - 0.65, color=K)
    canvas.text(xr + nw / 2 - 0.06, yb + nh + 0.07, r"$\mathbf{h} \leftarrow \mathbf{h} - \Delta t\,N_0 C\mathbf{e}$",
                ha="right", va="center", fontsize=FONT - 0.8, color=GREY)

    # Bottom arrow: h -> C^T h (exact C^T)
    arrow(canvas, (xr - 0.02, yb + nh / 2), (xl + nw + 0.02, yb + nh / 2), color=K, lw=0.75, scale=5.2)
    canvas.text((xl + nw + xr) / 2, yb + nh / 2 - 0.035, r"$C^\top$", ha="center", va="top", fontsize=FONT - 0.1, color=K)

    # Left arrow (HERO!): C^T h -> e (learned Hodge K) -- label placed in UPPER half of gap
    arrow(canvas, (xl + nw / 2, yb + nh + 0.015), (xl + nw / 2, yt - 0.015), color=BLUE, lw=1.25, scale=6.2)
    canvas.text(xl + nw / 2 + 0.06, yt - 0.08, r"Hodge $K$ (learned)", ha="left", va="center",
                fontsize=FONT - 0.55, fontweight="bold", color=BLUE)
    canvas.text(xl + nw / 2 + 0.06, yt - 0.19, r"$\mathbf{e} \leftarrow \mathbf{e} + \Delta t\,K(C^\top\mathbf{h}\!-\!M\mathbf{j})$",
                ha="left", va="center", fontsize=FONT - 0.8, color=BLUE)

    # Bottom curl^T icon (4 H faces around one E edge)
    jcx, jcy = 2.74, 2.46
    canvas.add_patch(Ellipse((jcx, jcy), 0.21, 0.10, fc="none", ec=RED, lw=0.7, zorder=4))
    arrow(canvas, (jcx, jcy - 0.10), (jcx, jcy + 0.11), color=BLUE, lw=0.85, scale=4.2)
    canvas.text(jcx + 0.16, jcy,
                r"curl $C^\top$: $\pm 1$ sum of 4 dual edges (also exact)",
                ha="left", va="center", fontsize=FONT - 0.65, color=GREY)


# =========================================================================
# PANEL (c): What Hodge K = S K_0 S + O does to one edge (2D grid visual!)
# =========================================================================
def draw_panel_c(canvas):
    letter(canvas, "c", 4.96, 4.38)
    cx = 5.96
    canvas.text(cx, 4.36, r"action of $K = SK_0S + O$ on one edge",
                ha="center", va="top", fontsize=FONT - 0.2, fontweight="bold", color=K)

    # 4x4 grid (5x5 nodes) showing target edge (center horizontal),
    # same-axis neighbors (K_0 in light blue), orthogonal octant edges (O in teal)
    gx0, gy0 = 5.14, 3.04
    gw, gh = 1.64, 1.12
    nx, ny = 4, 4
    dx, dy = gw / nx, gh / ny

    # Base thin grey grid
    for i in range(nx + 1):
        canvas.plot([gx0 + i * dx] * 2, [gy0, gy0 + gh], "-", color=LIGHT, lw=0.45, zorder=1)
    for j in range(ny + 1):
        canvas.plot([gx0, gx0 + gw], [gy0 + j * dy] * 2, "-", color=LIGHT, lw=0.45, zorder=1)
    # Grid nodes
    for i in range(nx + 1):
        for j in range(ny + 1):
            canvas.plot([gx0 + i * dx], [gy0 + j * dy], "o", color=GREY_MID, ms=1.4, zorder=2)

    # Center target horizontal edge: from (1, 2) -> (2, 2)
    # Actually use center of 4x4: edge between node (1,2)-(2,2) or better 5x4?
    # Let's use 4 cols (x=0..4) -> center edge is (1.5..2.5) if we do 5 cols!
    # Re-center with 5 cols (i=0..5), target edge is i=2 -> 3, row j=2 (exact center!)
    nx, ny = 5, 4
    dx, dy = gw / nx, gh / ny
    # Clear and redraw with 5x4! Wait: let's just draw cleanly from scratch with nx=5, ny=4
    # (Remove above base lines by not drawing twice — let's structure cleanly below)
    pass


def draw_panel_c_clean(canvas):
    letter(canvas, "c", 4.96, 4.38)
    cx = 5.96
    canvas.text(cx, 4.36, r"action of $K = SK_0S + O$ on one edge",
                ha="center", va="top", fontsize=FONT - 0.2, fontweight="bold", color=K)

    gx0, gy0 = 5.10, 3.04
    gw, gh = 1.72, 1.12
    nx, ny = 5, 4
    dx, dy = gw / nx, gh / ny

    # Base grid lines
    for i in range(nx + 1):
        canvas.plot([gx0 + i * dx] * 2, [gy0, gy0 + gh], "-", color=LIGHT, lw=0.45, zorder=1)
    for j in range(ny + 1):
        canvas.plot([gx0, gx0 + gw], [gy0 + j * dy] * 2, "-", color=LIGHT, lw=0.45, zorder=1)
    for i in range(nx + 1):
        for j in range(ny + 1):
            canvas.plot([gx0 + i * dx], [gy0 + j * dy], "o", color=GREY_MID, ms=1.3, zorder=2)

    # Same-axis (horizontal) neighbors for 25-pt K_0 stencil (in BLUE_LIGHT)
    # Target edge is horizontal edge (i=2..3, j=2)
    same_axis = [
        (0, 2), (1, 2), (3, 2), (4, 2),      # along same axis (distance 1 & 2)
        (1, 1), (2, 1), (3, 1),              # one row below
        (1, 3), (2, 3), (3, 3),              # one row above
        (2, 0), (2, 4),                      # two rows away
    ]
    pad = 0.035
    for i, j in same_axis:
        x1, x2 = gx0 + i * dx + pad, gx0 + (i + 1) * dx - pad
        y_ = gy0 + j * dy
        canvas.plot([x1, x2], [y_, y_], "-", color=BLUE_LIGHT, lw=1.7, solid_capstyle="round", zorder=3)

    # Orthogonal octant edges sharing endpoints (2, 2) and (3, 2) -> O (in TEAL)
    ortho_edges = [
        (2, 1, 2, 2), (2, 2, 2, 3),
        (3, 1, 3, 2), (3, 2, 3, 3),
    ]
    for i1, j1, i2, j2 in ortho_edges:
        x_ = gx0 + i1 * dx
        y1, y2 = gy0 + j1 * dy + pad, gy0 + j2 * dy - pad
        canvas.plot([x_, x_], [y1, y2], "-", color=TEAL, lw=1.7, solid_capstyle="round", zorder=3.5)

    # Target edge (2, 2) -> (3, 2) in bold BLUE arrow (self coefficient S)
    arrow(canvas, (gx0 + 2 * dx + 0.02, gy0 + 2 * dy), (gx0 + 3 * dx - 0.02, gy0 + 2 * dy),
          color=BLUE, lw=1.9, scale=6.5, z=5)

    # Compact legend directly below grid
    ly = 2.91
    # Item 1: target edge S
    canvas.plot([5.10, 5.26], [ly, ly], "-", color=BLUE, lw=1.9, solid_capstyle="round")
    canvas.text(5.31, ly, r"target edge: self $S$ (learned)", ha="left", va="center", fontsize=FONT - 0.7, color=K)
    # Item 2: K_0
    canvas.plot([5.10, 5.26], [ly - 0.14, ly - 0.14], "-", color=BLUE_LIGHT, lw=1.7, solid_capstyle="round")
    canvas.text(5.31, ly - 0.14, r"$K_0$: same-axis stencil (25-pt, fixed)", ha="left", va="center", fontsize=FONT - 0.7, color=K)
    # Item 3: O
    canvas.plot([5.10, 5.26], [ly - 0.28, ly - 0.28], "-", color=TEAL, lw=1.7, solid_capstyle="round")
    canvas.text(5.31, ly - 0.28, r"$O$: octant ortho edges (anisotropy)", ha="left", va="center", fontsize=FONT - 0.7, color=K)

    # Formula callout box at bottom of panel c
    box(canvas, 5.10, 2.34, 1.72, 0.21, fc=BLUE_PALE, ec=BLUE, lw=0.6, z=2)
    canvas.text(5.96, 2.445, r"$K = SK_0S + O$   (Yee: diag $1/\varepsilon$)",
                ha="center", va="center", fontsize=FONT - 0.55, color=K, zorder=4)


# =========================================================================
# PANEL (d): 20 nm voxels -> 3D CNN (Cholesky) -> 60 nm SPD tensor ellipsoids
#            + guaranteed physical invariants strip
# =========================================================================
def draw_panel_d(canvas):
    letter(canvas, "d", 0.04, 2.22)
    canvas.text(2.58, 2.20, "structure-preserving 3D CNN closure: 20 nm voxels to 60 nm SPD octant tensors",
                ha="center", va="top", fontsize=FONT - 0.2, fontweight="bold", color=K)

    # --- 1. Left: 9x9 20 nm voxels with 3x3 bold 60 nm cell grid ---
    vx0, vy0, vsz = 0.14, 0.78, 1.12
    # Diagonal SiN interface pattern on 9x9 fine voxels
    vox = np.zeros((9, 9))
    for r in range(9):
        for c in range(9):
            if (r + c >= 6 and r + c <= 10) or (r <= 2 and c <= 3) or (r >= 6 and c >= 6):
                vox[r, c] = 1.0
    # Clean diagonal band (matching user image 3!)
    vox[:] = 0.0
    coords = [
        (0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1),(2,2),
        (1,3),(2,3),(2,4),(3,2),(3,3),(3,4),(3,5),(4,3),(4,4),(4,5),
        (5,4),(5,5),(5,6),(5,7),(5,8),(6,5),(6,6),(6,7),(6,8),
        (7,5),(7,6),(8,5),(8,6),
    ]
    for r, c in coords:
        vox[8 - r, c] = 1.0

    canvas.imshow(vox, extent=(vx0, vx0 + vsz, vy0, vy0 + vsz),
                  cmap=ListedColormap(["white", "#A8B8CC"]), origin="lower",
                  interpolation="nearest", aspect="auto", zorder=2)
    # Fine 20 nm grid
    for k in range(1, 9):
        lw_ = 0.75 if k % 3 == 0 else 0.25
        col_ = K if k % 3 == 0 else LIGHT
        canvas.plot([vx0 + k * vsz / 9] * 2, [vy0, vy0 + vsz], "-", color=col_, lw=lw_, zorder=3 if k % 3 == 0 else 2.5)
        canvas.plot([vx0, vx0 + vsz], [vy0 + k * vsz / 9] * 2, "-", color=col_, lw=lw_, zorder=3 if k % 3 == 0 else 2.5)
    box(canvas, vx0, vy0, vsz, vsz, fc="none", ec=K, lw=0.75, z=4)
    canvas.text(vx0 + vsz / 2, vy0 - 0.05, r"20 nm voxels $\rho$ (design)", ha="center", va="top", fontsize=FONT - 0.55, color=K)
    canvas.text(vx0 + vsz / 2, vy0 - 0.19, r"$3\!\times\!3\!\times\!3$ voxels per 60 nm cell", ha="center", va="top", fontsize=FONT - 0.75, color=GREY)

    # --- 2. Middle: 3D CNN architecture (compact, faithful to user image 2!) ---
    # Top branch: 4x4x4 conv stride 3; Bottom branch: classical Kottke (48 ch) -> 1x1x1
    c1x, c1y, c1w, c1h = 1.42, 1.54, 0.76, 0.34
    box(canvas, c1x, c1y, c1w, c1h, fc=BLUE_PALE, ec=BLUE, lw=0.6, z=2)
    canvas.text(c1x + c1w / 2, c1y + c1h * 0.68, r"$4^3$ conv, stride 3", ha="center", va="center", fontsize=FONT - 0.75, color=K, zorder=4)
    canvas.text(c1x + c1w / 2, c1y + c1h * 0.26, r"20 $\to$ 60 nm (64 ch)", ha="center", va="center", fontsize=FONT - 0.9, color=GREY, zorder=4)

    c2x, c2y, c2w, c2h = 1.42, 0.86, 0.76, 0.34
    box(canvas, c2x, c2y, c2w, c2h, fc="#F6F6F4", ec=GREY, lw=0.6, z=2)
    canvas.text(c2x + c2w / 2, c2y + c2h * 0.68, "classical Kottke", ha="center", va="center", fontsize=FONT - 0.75, color=K, zorder=4)
    canvas.text(c2x + c2w / 2, c2y + c2h * 0.26, r"48 ch $\to$ $1^3$ conv", ha="center", va="center", fontsize=FONT - 0.85, color=GREY, zorder=4)

    # Arrows from 20 nm voxels to both branches
    arrow(canvas, (vx0 + vsz + 0.02, vy0 + vsz * 0.78), (c1x - 0.02, c1y + c1h / 2), color=K, lw=0.6, scale=4.8)
    arrow(canvas, (vx0 + vsz + 0.02, vy0 + vsz * 0.24), (c2x - 0.02, c2y + c2h / 2), color=K, lw=0.6, scale=4.8)

    # Sum node (+)
    sx, sy = 2.31, 1.37
    canvas.add_patch(Ellipse((sx, sy), 0.14, 0.14, fc="white", ec=K, lw=0.6, zorder=4))
    canvas.text(sx, sy, "+", ha="center", va="center", fontsize=FONT - 0.1, color=K, zorder=5)
    arrow(canvas, (c1x + c1w + 0.01, c1y + c1h / 2), (sx - 0.05, sy + 0.05), color=K, lw=0.55, scale=4.2, rad=-0.18)
    arrow(canvas, (c2x + c2w + 0.01, c2y + c2h / 2), (sx - 0.05, sy - 0.05), color=K, lw=0.55, scale=4.2, rad=0.18)

    # 4 Residual 3x3x3 blocks with teal skip connections!
    rx0, ry0, rw, rh, rgap = 2.50, 1.14, 0.24, 0.46, 0.07
    arrow(canvas, (sx + 0.07, sy), (rx0 - 0.01, sy), color=K, lw=0.55, scale=4.2)
    for b_i in range(4):
        bx_ = rx0 + b_i * (rw + rgap)
        box(canvas, bx_, ry0, rw, rh, fc=BLUE_PALE, ec=BLUE, lw=0.55, z=2)
        canvas.text(bx_ + rw / 2, ry0 + rh * 0.62, r"$3^3$", ha="center", va="center", fontsize=FONT - 0.7, fontweight="bold", color=K, zorder=4)
        canvas.text(bx_ + rw / 2, ry0 + rh * 0.28, "64", ha="center", va="center", fontsize=FONT - 0.85, color=GREY, zorder=4)
        # Skip connection over each block (teal)
        sk_y = ry0 + rh + 0.11
        canvas.plot([bx_ - 0.03, bx_ - 0.03, bx_ + rw + 0.03], [sy, sk_y, sk_y], "-", color=TEAL, lw=0.55, zorder=3)
        arrow(canvas, (bx_ + rw + 0.03, sk_y), (bx_ + rw + 0.03, sy + 0.02), color=TEAL, lw=0.55, scale=3.5)
        if b_i < 3:
            arrow(canvas, (bx_ + rw + 0.01, sy), (bx_ + rw + rgap - 0.01, sy), color=K, lw=0.5, scale=3.5)

    canvas.text(rx0 + 2 * rw + 1.5 * rgap, ry0 + rh + 0.17, "4 residual blocks (GELU, skip +)",
                ha="center", va="bottom", fontsize=FONT - 0.75, color=TEAL)

    # Receptive field bar below residual blocks (faithful to user image 2!)
    rf_y = 0.88
    rf_x1, rf_x2 = 2.48, 3.68
    canvas.plot([rf_x1, rf_x2], [rf_y, rf_y], "-", color=GREY, lw=0.55, zorder=2)
    for k in range(9):
        px = rf_x1 + k * (rf_x2 - rf_x1) / 8.0
        canvas.plot([px], [rf_y + 0.08], "o", color=BLUE if k == 4 else K, ms=2.6 if k == 4 else 1.5, zorder=3)
    canvas.plot([rf_x1, rf_x1], [rf_y - 0.03, rf_y + 0.03], "-", color=GREY, lw=0.55)
    canvas.plot([rf_x2, rf_x2], [rf_y - 0.03, rf_y + 0.03], "-", color=GREY, lw=0.55)
    canvas.text((rf_x1 + rf_x2) / 2, rf_y - 0.05, r"receptive field: 9 nodes ($\approx 560\,$nm)",
                ha="center", va="top", fontsize=FONT - 0.8, color=GREY)

    # Arrow from last ResBlock to 60 nm SPD tensor ellipsoid grid
    ex0, ey0, esz = 3.92, 0.78, 1.12
    arrow(canvas, (rx0 + 4 * rw + 3 * rgap + 0.02, sy), (ex0 - 0.03, sy), color=BLUE, lw=0.85, scale=5.5)
    canvas.text(3.79, sy + 0.08, r"$1^3$", ha="center", va="bottom", fontsize=FONT - 0.8, color=GREY)

    # --- 3. Right: 3x3 60 nm solver grid with anisotropic SPD tensor ellipsoids! ---
    box(canvas, ex0, ey0, esz, esz, fc=TEAL_PALE, ec=K, lw=0.75, z=2)
    for k in range(1, 3):
        canvas.plot([ex0 + k * esz / 3] * 2, [ey0, ey0 + esz], "-", color=TEAL, lw=0.45, alpha=0.6, zorder=2.5)
        canvas.plot([ex0, ex0 + esz], [ey0 + k * esz / 3] * 2, "-", color=TEAL, lw=0.45, alpha=0.6, zorder=2.5)

    # Ellipsoids matched to the local interface orientation of each 3x3 block!
    # (row from bottom 0..2, col 0..2) -> (width, height, angle_deg)
    ellipses_cfg = [
        [(0.15, 0.15, 0),   (0.24, 0.13, -18), (0.24, 0.12, -52)],  # bottom row
        [(0.24, 0.13, -25), (0.26, 0.12, -45), (0.24, 0.13, -65)],  # middle row
        [(0.25, 0.12, -48), (0.23, 0.13, -72), (0.15, 0.15, 0)],    # top row
    ]
    cell_s = esz / 3.0
    for r in range(3):
        for c in range(3):
            ew_, eh_, ang = ellipses_cfg[r][c]
            ec_x = ex0 + (c + 0.5) * cell_s
            ec_y = ey0 + (r + 0.5) * cell_s
            canvas.add_patch(Ellipse((ec_x, ec_y), ew_, eh_, angle=ang,
                                     fc="white", ec=TEAL, lw=0.95, zorder=4))

    canvas.text(ex0 + esz / 2, ey0 + esz + 0.04, r"$T_o = (L\!+\!\Delta L)(L\!+\!\Delta L)^\top \succeq 0$",
                ha="center", va="bottom", fontsize=FONT - 0.65, color=TEAL)
    canvas.text(ex0 + esz / 2, ey0 - 0.05, "60 nm SPD tensors (solver)", ha="center", va="top", fontsize=FONT - 0.55, color=K)
    canvas.text(ex0 + esz / 2, ey0 - 0.19, "48 Cholesky + 3 pole weights", ha="center", va="top", fontsize=FONT - 0.75, color=GREY)

    # --- 4. Bottom compact invariants strip (clean, horizontal, zero wasted space!) ---
    iy_b, ih_b = 0.14, 0.34
    box(canvas, 0.14, iy_b, 4.90, ih_b, fc="white", ec=K, lw=LW, z=2)
    canvas.text(0.21, iy_b + ih_b / 2, "guaranteed:", ha="left", va="center",
                fontsize=FONT - 0.6, fontweight="bold", color=K, zorder=4)
    invs = [
        (r"$DC=0$", "Gauss"),
        (r"$\Delta\mathcal{E}=0$", "energy"),
        (r"$\rho_{\mathrm{CFL}}=0.784$", "stable"),
        (r"$t\leftrightarrow -t$", "exact adjoint"),
        (r"$M=M^\top$", "passive"),
    ]
    xs_inv = [0.96, 1.72, 2.52, 3.44, 4.34]
    for (sym, lab), xi in zip(invs, xs_inv):
        canvas.text(xi, iy_b + ih_b * 0.66, sym, ha="center", va="center", fontsize=FONT - 0.65, color=BLUE, zorder=4)
        canvas.text(xi, iy_b + ih_b * 0.24, lab, ha="center", va="center", fontsize=FONT - 0.85, color=GREY, zorder=4)


# =========================================================================
# PANEL (e): Cost relative to the 20 nm reference grid
# =========================================================================
def draw_panel_e(fig, canvas, W, Hfig):
    letter(canvas, "e", 5.14, 2.22)
    ax = fig.add_axes([5.72 / W, 0.44 / Hfig, 1.22 / W, 1.56 / Hfig])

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
    ax.set_xlabel("relative to 20 nm grid", fontsize=FONT - 0.35, labelpad=2)
    ax.axvline(1.0, color=LIGHT, lw=0.45, ls=":", zorder=1)
    frame(ax)


def main():
    W, Hfig = 7.0, 4.46
    fig = plt.figure(figsize=(W, Hfig))
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, W)
    canvas.set_ylim(0, Hfig)
    canvas.axis("off")

    draw_panel_a(fig, canvas, W, Hfig)
    draw_panel_b(canvas)
    draw_panel_c_clean(canvas)
    draw_panel_d(canvas)
    draw_panel_e(fig, canvas, W, Hfig)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "fig1_concept_v2.pdf")
    fig.savefig(OUTDIR / "fig1_concept_v2.png", dpi=300)
    plt.close(fig)
    print("Saved:", OUTDIR / "fig1_concept_v2.pdf")


if __name__ == "__main__":
    main()
