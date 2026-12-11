"""Fig. 1 (Master Full-Page Edition, decluttered):
High-breathing-room, minimal-text schematic combining v1 and v2 in SPECTRA-RCWA style.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgb
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

# Paths
ROOT = Path(__file__).resolve().parents[1]
FIGDATA = ROOT / "paper" / "figdata"
OUTDIR = ROOT / "paper" / "manuscript" / "figures"

# Palette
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
# colour roles: learned = blue (as in Figs 2-8), fixed and exact = grey, E = green, H = red, adjoint = orange
EF = "#1B7F5C"
HF = RED
ADJ = "#E08A1E"
MAT = "#5E6E82"
FIXED = "#9A9EA6"
K = "black"
LW = 0.6
LF = 0.36          # height of the time axis under the leapfrog loop
DY = 2.20 + LF     # height added for the two-row panel d; rows a-c and the CNN row move up by DY
SHIFT = 0.98       # height removed at the bottom when panel e moved to Table 1
EXTRA = 0.84       # height the leapfrog box gains from the shorter panel e
FONT = 7.4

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


def elbow(ax, pts, color=K, lw=LW, scale=5.5, r=0.08, z=6, head=True):
    """Polyline through pts with rounded corners of radius r, arrowhead at the last point."""
    pts = [np.asarray(p, float) for p in pts]
    verts, codes = [pts[0]], [MPath.MOVETO]
    for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        rr = min(r, np.linalg.norm(a - b) / 2, np.linalg.norm(c - b) / 2)
        verts += [b + rr * u, b, b + rr * v]
        codes += [MPath.LINETO, MPath.CURVE3, MPath.CURVE3]
    verts.append(pts[-1]); codes.append(MPath.LINETO)
    ax.add_patch(FancyArrowPatch(path=MPath(verts, codes), arrowstyle="-|>" if head else "-", mutation_scale=scale,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z))


def box(ax, x, y, w, h, fc="white", ec=K, lw=LW, ls="-", z=2, r=0.0):
    """Rectangle, with corners of radius r."""
    kw = dict(fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **kw) if r else Rectangle((x, y), w, h, **kw))


def frame(ax):
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(LW)
        ax.spines[side].set_color(K)
    ax.tick_params(which="both", direction="in", top=True, right=True)


def letter(ax, s, x, y):
    ax.text(x, y, s, fontsize=FONT + 1.4, fontweight="bold", ha="left", va="top", color=K)


# =========================================================================
# ROW 1, PANEL (a): 16-layer SiN volumetric lens to scale
# =========================================================================
VOX = 0.02


def lens_slice():
    T = json.loads((FIGDATA / "lens_table.json").read_text(encoding="utf-8"))
    L16 = next(r for r in T if r["case"] == "D10, H 1.92" and r["layers"] == 16 and r["arm"] == "learned")
    q = torch.load(ROOT / "runs_pod" / L16["path"] / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"][0].numpy()
    full = np.concatenate([q[:, :, ::-1], q], 2)
    full = np.concatenate([full[:, ::-1], full], 1)
    n = full.shape[-1]
    return full[:, n // 2].astype(float), n, L16["f"]


def draw_lens(fig, W, Hfig, sl, n, f_len, rect):
    ax = fig.add_axes(rect)
    ext = n * VOX / 2.0
    H_stack, clad = 1.92, 0.60
    top = H_stack + clad
    fz = top + f_len
    ax.set_xlim(-6.15, 6.15)
    ax.set_ylim(-1.05, fz + 0.95)
    ax.axhspan(-1.05, top, color=BG, lw=0, zorder=0)
    ax.plot([-6.15, 6.15], [top, top], "-", color=LIGHT, lw=0.4, zorder=0.5)
    ax.imshow(np.ma.masked_equal(sl, 0), cmap=ListedColormap([MAT]), origin="lower",
              extent=(-ext, ext, 0, H_stack), aspect="auto", zorder=1, vmin=0, vmax=1, interpolation="nearest")
    for x0 in (-5.0, -2.8, 0.0, 2.8, 5.0):
        ax.plot([x0, x0], [-1.0, 0.0], color=RED, lw=0.55, zorder=2)
        ax.plot([x0, 0.0], [top, fz], color=RED, lw=0.55, zorder=2)
    ax.plot(0.0, fz, "o", color=RED, ms=2.4, zorder=3)
    ax.annotate("", xy=(-5.0, -0.36), xytext=(5.0, -0.36),
                arrowprops=dict(arrowstyle="<|-|>", mutation_scale=4.2, lw=0.5, color=K, shrinkA=0, shrinkB=0))
    ax.text(0.0, -0.50, r"$D = 10\,\mu\mathrm{m}$", fontsize=FONT - 0.7, ha="center", va="top",
            bbox=dict(fc=BG, ec="none", pad=0.3), color=K)
    ax.text(-5.88, top - 0.32, r"$\mathrm{SiO}_2$", fontsize=FONT - 0.7, va="center", ha="left")
    ax.text(-5.88, top + 0.48, "air", fontsize=FONT - 0.7, va="center", ha="left")
    ax.text(0.45, fz + 0.05, "focus", fontsize=FONT - 0.6, va="center", ha="left")
    ax.text(-5.88, fz + 0.35, r"$f = 5.1\,\mu\mathrm{m}$" + "\nNA 0.7", fontsize=FONT - 0.9, va="top", ha="left", linespacing=1.15)
    ax.set_xlabel(r"$x$ ($\mu\mathrm{m}$)", labelpad=1.5)
    ax.set_ylabel(r"$z$ ($\mu\mathrm{m}$)", labelpad=1.5)
    ax.set_xticks([-5, 0, 5])
    ax.set_yticks([0, 2, 4, 6, 8])
    frame(ax)
    return ax, ext


def draw_panel_a(fig, cv, W, Hfig):
    """16-layer lens to scale."""
    letter(cv, "a", 0.04, 5.96)
    sl, n, f_len = lens_slice()
    draw_lens(fig, W, Hfig, sl, n, f_len, [0.36 / W, (4.30 + DY - SHIFT) / Hfig, 1.12 / W, 1.56 / Hfig])


# =========================================================================
# ROW 1, PANEL (b): subcell structure enters through the edges of the coarse grid (real held-out stack and network)
# =========================================================================
DOWN, UP, NEUTRAL = "#D81B72", BLUE, "#D3D5D9"
DLIM = 8.0                                        # colour range of the edges, per cent


def draw_panel_b(cv):
    """One 0.36 um window of a held-out stack (fig1_edge_draft.py): 20 nm voxels, SiN fraction of the 60 nm cells, and the edge
    permittivities of the trained network relative to the arithmetic mean around each edge. Ellipses: the arithmetic (long axis)
    and harmonic mean of the voxels of each cell, anisotropy drawn 4 times larger."""
    letter(cv, "b", 1.66, 5.96)
    d = np.load(FIGDATA / "fig1_edges.npz")
    q, (e1, e0) = d["q"], d["E"]
    f = q.reshape(6, 3, 6, 3).mean((1, 3))
    gy, gx = np.gradient(gaussian_filter(d["big"], 1.5))
    nrm = [g[6:-6, 6:-6].reshape(6, 3, 6, 3).mean((1, 3)) for g in (gx, gy)]
    ratio = 1 / (f / e1 + (1 - f) / e0) / (f * e1 + (1 - f) * e0)
    s, y0 = 0.86, 4.80
    xs = [1.82, 2.82, 3.82]
    for x, v in zip(xs, (q, f, f)):               # one tint for all three maps, light enough for the edges and ellipses
        cv.imshow(np.array([[mix(MAT, 1 - 0.5 * c) for c in r] for r in v]), origin="lower", extent=(x, x + s, y0, y0 + s), interpolation="nearest", aspect="auto", zorder=2)
    lines = lambda x, m, c, lw: cv.add_collection(LineCollection(
        [[(x + a * s / m, y0), (x + a * s / m, y0 + s)] for a in range(m + 1)] + [[(x, y0 + a * s / m), (x + s, y0 + a * s / m)] for a in range(m + 1)],
        colors=c, linewidths=lw, zorder=3))
    lines(xs[0], 18, LIGHT, 0.2)
    lines(xs[1], 6, GREY, 0.5)
    box(cv, xs[0], y0, s, s, fc="none", ec=GREY, lw=0.5, z=4)
    h, x = s / 6, xs[2]
    seg, val = [], []
    for c in (0, 1):
        for (j, i), v in np.ndenumerate(100 * (d[f"L{c}"] / d[f"M{c}"] - 1)):
            seg.append([(x + i * h, y0 + j * h), (x + (i + (c == 0)) * h, y0 + (j + (c == 1)) * h)])
            val.append(v)
    o = np.argsort(np.abs(val))
    val = np.array(val)[o]
    lc = LineCollection([seg[k] for k in o], cmap=LinearSegmentedColormap.from_list("edge", [DOWN, NEUTRAL, UP]), norm=Normalize(-DLIM, DLIM),
                        linewidths=0.6 + 1.9 * np.minimum(np.abs(val) / DLIM, 1), capstyle="round", zorder=4)
    lc.set_array(val)
    cv.add_collection(lc)
    for (j, i), r in np.ndenumerate(ratio):
        w = 1 - 4 * (1 - r)
        cv.add_patch(Ellipse((x + (i + 0.5) * h, y0 + (j + 0.5) * h), 0.54 * h, 0.54 * h * w, fc="none", ec=K, lw=0.45, zorder=5,
                             angle=np.degrees(np.arctan2(nrm[1][j, i], nrm[0][j, i])) + 90 if w < 1 else 0))
    for x, a in zip(xs, ("20 nm voxels", "60 nm cells", "60 nm edges")):
        cv.text(x + s / 2, y0 + s + 0.04, a, ha="center", va="bottom", fontsize=FONT - 0.6, fontweight="bold")
    for x, a in zip(xs, ("design", "mean only", "learned")):
        cv.text(x + s / 2, y0 - 0.05, a, ha="center", va="top", fontsize=FONT - 0.7, color=BLUE if a == "learned" else GREY)
    for x in xs[:2]:
        arrow(cv, (x + s + 0.02, y0 + s / 2), (x + 1.0 - 0.025, y0 + s / 2), color=GREY, lw=0.7, scale=4.5)
    # colour bar under the third map
    bx, by, bw, bh = xs[2], 4.46, s, 0.06
    cv.imshow(np.linspace(0, 1, 128)[None], cmap=lc.cmap, extent=(bx, bx + bw, by, by + bh), aspect="auto", zorder=2)
    box(cv, bx, by, bw, bh, fc="none", ec=K, lw=0.4, z=3)
    for a, l in ((0, f"\u2212{DLIM:.0f}%"), (0.5, "0"), (1, f"+{DLIM:.0f}%")):
        cv.text(bx + a * bw, by - 0.03, l, ha="center", va="top", fontsize=FONT - 1.2)
    cv.text(bx - 0.16, by + bh / 2, "edge permittivity relative to mean", ha="right", va="center", fontsize=FONT - 1.2, color=K)
    cv.set_xlim(0, 7.0)
    cv.set_ylim(0, 6.02)


# =========================================================================
# ROW 1, PANEL (c): Action of K = S K_0 S + O on one grid edge (cleaner!)
# =========================================================================
def draw_panel_c(canvas):
    letter(canvas, "c", 4.74, 5.96)
    cx = 5.88
    canvas.text(cx, 5.94, r"$K = SK_0S + O$ on one edge",
                ha="center", va="top", fontsize=FONT - 0.1, fontweight="bold", color=K)

    gx0, gy0 = 5.18, 4.62
    gw, gh = 1.40, 1.12  # square cells: gw/nx = gh/ny
    nx, ny = 5, 4
    dx, dy = gw / nx, gh / ny

    for i in range(nx + 1):
        canvas.plot([gx0 + i * dx] * 2, [gy0, gy0 + gh], "-", color=LIGHT, lw=0.45, zorder=1)
    for j in range(ny + 1):
        canvas.plot([gx0, gx0 + gw], [gy0 + j * dy] * 2, "-", color=LIGHT, lw=0.45, zorder=1)
    for i in range(nx + 1):
        for j in range(ny + 1):
            canvas.plot([gx0 + i * dx], [gy0 + j * dy], "o", color=GREY_MID, ms=1.3, zorder=2)

    same_axis = [
        (0, 2), (1, 2), (3, 2), (4, 2),
        (1, 1), (2, 1), (3, 1),
        (1, 3), (2, 3), (3, 3),
        (2, 0), (2, 4),
    ]
    pad = 0.038
    for i, j in same_axis:
        x1, x2 = gx0 + i * dx + pad, gx0 + (i + 1) * dx - pad
        y_ = gy0 + j * dy
        canvas.plot([x1, x2], [y_, y_], "-", color=FIXED, lw=1.8, solid_capstyle="round", zorder=3)

    ortho_edges = [
        (2, 1, 2, 2), (2, 2, 2, 3),
        (3, 1, 3, 2), (3, 2, 3, 3),
    ]
    for i1, j1, i2, j2 in ortho_edges:
        x_ = gx0 + i1 * dx
        y1, y2 = gy0 + j1 * dy + pad, gy0 + j2 * dy - pad
        canvas.plot([x_, x_], [y1, y2], "-", color=BLUE_LIGHT, lw=1.8, solid_capstyle="round", zorder=3.5)

    arrow(canvas, (gx0 + 2 * dx + 0.02, gy0 + 2 * dy), (gx0 + 3 * dx - 0.02, gy0 + 2 * dy),
          color=BLUE, lw=2.0, scale=6.8, z=5)

    # Crisp minimal 3-item legend
    ly = 4.46
    canvas.plot([5.02, 5.18], [ly, ly], "-", color=BLUE, lw=1.9, solid_capstyle="round")
    canvas.text(5.24, ly, r"$S$: self edge (learned)", ha="left", va="center", fontsize=FONT - 0.65, color=K)
    canvas.plot([5.02, 5.18], [ly - 0.14, ly - 0.14], "-", color=FIXED, lw=1.8, solid_capstyle="round")
    canvas.text(5.24, ly - 0.14, r"$K_0$: 25-pt dispersion (fixed)", ha="left", va="center", fontsize=FONT - 0.65, color=K)
    canvas.plot([5.02, 5.18], [ly - 0.28, ly - 0.28], "-", color=BLUE_LIGHT, lw=1.8, solid_capstyle="round")
    canvas.text(5.24, ly - 0.28, r"$O$: octant anisotropy (learned)", ha="left", va="center", fontsize=FONT - 0.65, color=K)


# =========================================================================
# ROW 2, PANEL (d): CLEAN END-TO-END ARCHITECTURE (generous breathing room)
# =========================================================================
def draw_panel_d(canvas):
    canvas.plot([0.08, 6.94], [4.02, 4.02], "-", color="#E2E4E8", lw=0.55)
    letter(canvas, "d", 0.04, 3.96)

    # -----------------------------------------------------------------
    # STAGE 1 (LEFT): 3D CNN CLOSURE (x: 0.12 .. 3.88)
    # -----------------------------------------------------------------
    canvas.text(2.00, 3.94, "3D CNN correction (once per run; trained offline)",
                ha="center", va="top", fontsize=FONT - 0.15, fontweight="bold", color=K)
    box(canvas, 0.12, 2.22, 3.76, 1.56, fc="#E6EFFA", ec=BLUE, lw=0.9, z=1, r=0.08)

    # 1a. 9x9 20 nm voxels
    vx0, vy0, vsz = 0.21, 2.62, 0.80
    vox = np.zeros((9, 9))
    coords = [
        (0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1),(2,2),
        (1,3),(2,3),(2,4),(3,2),(3,3),(3,4),(3,5),(4,3),(4,4),(4,5),
        (5,4),(5,5),(5,6),(5,7),(5,8),(6,5),(6,6),(6,7),(6,8),
        (7,5),(7,6),(8,5),(8,6),
    ]
    for r, c in coords:
        vox[8 - r, c] = 1.0
    canvas.imshow(vox, extent=(vx0, vx0 + vsz, vy0, vy0 + vsz),
                  cmap=ListedColormap(["white", mix(MAT, 0.45)]), origin="lower",
                  interpolation="nearest", aspect="auto", zorder=2)
    for k in range(1, 9):
        lw_ = 0.7 if k % 3 == 0 else 0.22
        col_ = K if k % 3 == 0 else LIGHT
        canvas.plot([vx0 + k * vsz / 9] * 2, [vy0, vy0 + vsz], "-", color=col_, lw=lw_, zorder=3 if k % 3 == 0 else 2.5)
        canvas.plot([vx0, vx0 + vsz], [vy0 + k * vsz / 9] * 2, "-", color=col_, lw=lw_, zorder=3 if k % 3 == 0 else 2.5)
    box(canvas, vx0, vy0, vsz, vsz, fc="none", ec=K, lw=0.7, z=4)
    canvas.text(vx0 + vsz / 2, vy0 - 0.08, r"20 nm voxels $\rho$", ha="center", va="top", fontsize=FONT - 0.65, color=K)

    # 1b. Parallel input stems: 4^3 conv (top) + subpixel smoothing (bottom)
    c1x, c1y, c1w, c1h = 1.13, 3.18, 0.46, 0.30
    box(canvas, c1x, c1y, c1w, c1h, fc=BLUE_PALE, ec=BLUE, lw=0.55, z=2, r=0.05)
    canvas.text(c1x + c1w / 2, c1y + c1h * 0.66, r"$4^3$ conv", ha="center", va="center", fontsize=FONT - 0.85, color=K, zorder=4)
    canvas.text(c1x + c1w / 2, c1y + c1h * 0.24, "stride 3", ha="center", va="center", fontsize=FONT - 1.0, color=GREY, zorder=4)

    c2x, c2y, c2w, c2h = 1.13, 2.66, 0.46, 0.30
    box(canvas, c2x, c2y, c2w, c2h, fc="#F6F6F4", ec=GREY, lw=0.55, z=2, r=0.05)
    canvas.text(c2x + c2w / 2, c2y + c2h * 0.69, "subpixel", ha="center", va="center", fontsize=FONT - 0.95, color=K, zorder=4)
    canvas.text(c2x + c2w / 2, c2y + c2h * 0.29, "smoothing", ha="center", va="center", fontsize=FONT - 0.95, color=K, zorder=4)

    arrow(canvas, (vx0 + vsz + 0.015, vy0 + vsz * 0.78), (c1x - 0.015, c1y + c1h / 2), color=K, lw=0.55, scale=4.2)
    arrow(canvas, (vx0 + vsz + 0.015, vy0 + vsz * 0.24), (c2x - 0.015, c2y + c2h / 2), color=K, lw=0.55, scale=4.2)

    # Stem fusion node (+)
    sx, sy = 1.72, 3.07
    canvas.add_patch(Ellipse((sx, sy), 0.11, 0.11, fc="white", ec=K, lw=0.55, zorder=5))
    canvas.text(sx, sy, "+", ha="center", va="center", fontsize=FONT - 0.4, color=K, zorder=6)
    arrow(canvas, (c1x + c1w + 0.01, c1y + c1h / 2), (sx - 0.04, sy + 0.04), color=K, lw=0.5, scale=3.6, rad=-0.16)
    arrow(canvas, (c2x + c2w + 0.01, c2y + c2h / 2), (sx - 0.04, sy - 0.04), color=K, lw=0.5, scale=3.6, rad=0.16)

    # 1c. 4 Residual 3D Conv Blocks (clean 3D slabs + circular (+) skip nodes, minimal internal text)
    rx0, ry0, rw, rh = 1.87, 2.84, 0.16, 0.42
    rgap = 0.118
    arrow(canvas, (sx + 0.055, sy), (rx0 - 0.012, sy), color=K, lw=0.55, scale=3.8)
    for b_i in range(4):
        bx_ = rx0 + b_i * (rw + rgap)
        for d_k in (2, 1):
            off = d_k * 0.015
            box(canvas, bx_ + off, ry0 + off, rw, rh,
                fc=mix(BLUE, 0.90 - 0.06 * d_k), ec=BLUE_LIGHT, lw=0.4, z=2.0 + 0.1 * (2 - d_k), r=0.03)
        box(canvas, bx_, ry0, rw, rh, fc=BLUE_PALE, ec=BLUE, lw=0.6, z=3, r=0.03)
        canvas.text(bx_ + rw / 2, ry0 + rh / 2, r"$3^3$", ha="center", va="center",
                    fontsize=FONT - 0.5, fontweight="bold", color=K, zorder=4)

        px_ = bx_ + rw + rgap * 0.63
        canvas.add_patch(Ellipse((px_, sy), 0.072, 0.072, fc="white", ec=BLUE, lw=0.6, zorder=5))
        canvas.text(px_, sy, "+", ha="center", va="center", fontsize=FONT - 1.3, fontweight="bold", color=BLUE, zorder=6)
        arrow(canvas, (bx_ + rw + 0.032, sy), (px_ - 0.038, sy), color=K, lw=0.45, scale=2.7)

        sk_x0 = bx_ - 0.030 if b_i == 0 else bx_ - rgap * 0.37
        sk_y = ry0 + rh + 0.12
        canvas.plot([sk_x0, sk_x0, px_], [sy, sk_y, sk_y], "-", color=BLUE_LIGHT, lw=0.6, zorder=4)
        arrow(canvas, (px_, sk_y), (px_, sy + 0.038), color=BLUE_LIGHT, lw=0.6, scale=3.1)

        if b_i < 3:
            arrow(canvas, (px_ + 0.038, sy), (bx_ + rw + rgap - 0.01, sy), color=K, lw=0.45, scale=2.7)

    rb_mid = rx0 + 1.5 * (rw + rgap) + rw / 2 + 0.03
    canvas.text(rb_mid, ry0 + rh + 0.16, "4 ResBlocks (64 ch)",
                ha="center", va="bottom", fontsize=FONT - 0.75, fontweight="bold", color=BLUE)

    # Receptive field bar below ResBlocks
    rf_y = 2.57
    rf_x1, rf_x2 = 1.88, 2.90
    canvas.plot([rf_x1, rf_x2], [rf_y, rf_y], "-", color=GREY, lw=0.5, zorder=2)
    for k in range(9):
        px = rf_x1 + k * (rf_x2 - rf_x1) / 8.0
        canvas.plot([px], [rf_y + 0.07], "o", color=BLUE if k == 4 else K, ms=2.3 if k == 4 else 1.2, zorder=3)
    canvas.plot([rf_x1, rf_x1], [rf_y - 0.025, rf_y + 0.025], "-", color=GREY, lw=0.5)
    canvas.plot([rf_x2, rf_x2], [rf_y - 0.025, rf_y + 0.025], "-", color=GREY, lw=0.5)
    canvas.text((rf_x1 + rf_x2) / 2, rf_y - 0.06, r"RF $\approx 560\,$nm",
                ha="center", va="top", fontsize=FONT - 0.85, color=GREY)

    # 1d. 1^3 -> 3x3 60 nm SPD tensor ellipsoid grid
    ex0, ey0, esz = 3.14, 2.68, 0.66
    last_plus_x = rx0 + 3 * (rw + rgap) + rw + rgap * 0.63
    arrow(canvas, (last_plus_x + 0.038, sy), (ex0 - 0.02, sy), color=BLUE, lw=0.75, scale=4.5)
    canvas.text((last_plus_x + 0.038 + ex0) / 2, sy + 0.055, r"$1^3$", ha="center", va="bottom", fontsize=FONT - 0.9, color=GREY)

    box(canvas, ex0, ey0, esz, esz, fc=BLUE_PALE, ec=K, lw=0.7, z=2)
    for k in range(1, 3):
        canvas.plot([ex0 + k * esz / 3] * 2, [ey0, ey0 + esz], "-", color=BLUE_LIGHT, lw=0.4, alpha=0.8, zorder=2.5)
        canvas.plot([ex0, ex0 + esz], [ey0 + k * esz / 3] * 2, "-", color=BLUE_LIGHT, lw=0.4, alpha=0.8, zorder=2.5)

    ellipses_cfg = [
        [(0.088, 0.088, 0),   (0.142, 0.078, -18), (0.142, 0.072, -52)],
        [(0.142, 0.078, -25), (0.155, 0.072, -45), (0.142, 0.078, -65)],
        [(0.146, 0.072, -48), (0.138, 0.078, -72), (0.088, 0.088, 0)],
    ]
    cell_s = esz / 3.0
    for r in range(3):
        for c in range(3):
            ew_, eh_, ang = ellipses_cfg[r][c]
            canvas.add_patch(Ellipse((ex0 + (c + 0.5) * cell_s, ey0 + (r + 0.5) * cell_s),
                                     ew_, eh_, angle=ang, fc="white", ec=BLUE, lw=0.8, zorder=4))

    canvas.text(ex0 + esz + 0.03, ey0 + esz + 0.19, r"$T_o=(L\!+\!\Delta L)(L\!+\!\Delta L)^\top\!\succeq\!0$",
                ha="right", va="bottom", fontsize=FONT - 1.05, color=BLUE)
    arrow(canvas, (ex0 + esz / 2, ey0 + esz + 0.17), (ex0 + esz / 2, ey0 + esz + 0.025),
          color=BLUE, lw=0.45, scale=3.5)
    canvas.text(ex0 + esz / 2, ey0 - 0.08, "60 nm SPD tensors", ha="center", va="top", fontsize=FONT - 0.65, color=K)

    # -----------------------------------------------------------------
    # TOP ROW, RIGHT: objective J and the adjoint back to rho (local coordinates of the top canvas)
    # -----------------------------------------------------------------
    rx, ry, rw, rh = 5.72, 2.46, 1.10, 1.08
    box(canvas, rx, ry, rw, rh, fc="white", ec=K, lw=LW, z=2, r=0.08)
    canvas.text(rx + rw / 2, ry + rh - 0.06, r"focus, $J$", ha="center", va="top", fontsize=FONT - 0.2, color=K, zorder=5)
    fx, fy, fw, fh = rx + 0.08, ry + 0.27, rw - 0.16, 0.50
    box(canvas, fx, fy, fw, fh, fc="white", ec=K, lw=0.45, z=3, r=0.04)
    wl = np.linspace(0, 1, 40)
    spec = 0.72 + 0.12 * np.sin(4.5 * wl) + 0.05 * np.cos(11 * wl)
    canvas.plot(fx + 0.03 + (fw - 0.06) * wl, fy + 0.04 + (fh - 0.08) * spec, "-", color=BLUE, lw=0.9, zorder=4)
    canvas.plot([fx + 0.03, fx + fw - 0.03], [fy + 0.04 + (fh - 0.08) * 0.78] * 2, ":", color=GREY_MID, lw=0.5, zorder=3.8)
    canvas.text(rx + rw / 2, ry + 0.07, r"51 $\lambda$", ha="center", va="bottom", fontsize=FONT - 0.6, color=GREY, zorder=5)

    ya = sy
    # the 16-layer design on the adjoint path: J -> lens -> voxels
    sx0, sxr = draw_design_stack(canvas, 4.80, 2.58)
    arrow(canvas, (rx - 0.02, ya), (sxr + 0.03, ya), color=ADJ, lw=0.95, scale=5.5)
    elbow(canvas, [(sx0 - 0.03, ya), (3.98, ya), (3.98, 2.31), (0.975, 2.31), (0.975, 2.605)], color=ADJ, lw=0.95, scale=5.5, r=0.10)
    canvas.text(2.45, 2.33, "to the voxels, through the fixed network", ha="center", va="bottom",
                fontsize=FONT - 1.0, color=ADJ, zorder=7)
    canvas.text(4.80, 3.90, "exact discrete adjoint (time-reversed reconstruction)\n" + r"$\Rightarrow\ \partial J/\partial\rho$ on every voxel of the lens",
                ha="center", va="top", fontsize=FONT - 0.8, color=ADJ, linespacing=1.2)
    canvas.text(4.80, 2.52, r"design $\rho$, 16 layers (4 shown)", ha="center", va="top", fontsize=FONT - 1.1, color=GREY)
    return dict(tens_x=ex0 + esz / 2, cnn_bottom=2.22, J_x=rx + rw / 2, J_bottom=ry)


def design_layers(layers=(1, 6, 10, 15), nd=102):
    """Four layers of the 16-layer lens, full aperture, block-averaged to nd x nd for drawing."""
    T = json.loads((FIGDATA / "lens_table.json").read_text(encoding="utf-8"))
    L16 = next(r for r in T if r["case"] == "D10, H 1.92" and r["layers"] == 16 and r["arm"] == "learned")
    q = torch.load(ROOT / "runs_pod" / L16["path"] / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"][0].numpy()
    out = []
    for l in layers:
        a = q[6 * l + 3].astype(float)
        a = np.concatenate([a[:, ::-1], a], 1)
        a = np.concatenate([a[::-1], a], 0)
        c, h = a.shape[0] // 2, 255              # lens radius 250 voxels, centred at c
        a = a[c - h:c + h, c - h:c + h]
        b = 2 * h // nd
        assert nd * b == 2 * h
        out.append(a.reshape(nd, b, nd, b).mean((1, 3)))
    return out


def draw_design_stack(cv, xc, y0, w=0.92, v=(0.42, 0.26), dz=0.21, th=0.035):
    """Isometric stack of design layers (bottom first); returns the left and right x of the stack."""
    imgs = design_layers()
    x0 = xc - (w + v[0]) / 2
    cmap = ListedColormap([mix(MAT, 1 - t) for t in np.linspace(0.05, 1.0, 64)])
    for k, im in enumerate(imgs):
        yb = y0 + k * dz
        P0, P1, P2, P3 = (x0, yb), (x0 + w, yb), (x0 + w + v[0], yb + v[1]), (x0 + v[0], yb + v[1])
        cv.add_patch(Polygon([P0, P1, (P1[0], P1[1] - th), (P0[0], P0[1] - th)], closed=True, fc=mix(MAT, 0.55), ec="none", zorder=3 + k))
        cv.add_patch(Polygon([P1, P2, (P2[0], P2[1] - th), (P1[0], P1[1] - th)], closed=True, fc=mix(MAT, 0.35), ec="none", zorder=3 + k))
        tr = Affine2D().from_values(w, 0, v[0], v[1], x0, yb) + cv.transData
        art = cv.imshow(im, extent=(0, 1, 0, 1), origin="lower", cmap=cmap, vmin=0, vmax=1, interpolation="nearest", zorder=3.2 + k)
        art.set_transform(tr)
        cv.add_patch(Polygon([P0, P1, P2, P3], closed=True, fc="none", ec=GREY, lw=0.4, zorder=3.3 + k))
    return x0, x0 + w + v[0]


def draw_panel_d_leapfrog(g, d):
    """Bottom row of panel d: one leapfrog step as fields on a 2 x 2 x 2 Yee lattice, arranged as a 2 x 2 loop,
    e on edges -> C e (circulation per face) -> h through faces -> C^T h - M j (circulation around each edge),
    and the learned Hodge K on the left side that closes the loop to e^{n+1}."""
    tx, cb, jx, jb = d["tens_x"], d["cnn_bottom"] + DY - LF, d["J_x"], d["J_bottom"] + DY - LF
    bx, by, bw, bh = 0.12, 1.90 - LF - EXTRA, 5.50, 2.22 + LF + EXTRA
    box(g, bx, by, bw, bh, fc="#FEF8F9", ec=K, lw=0.75, z=1, r=0.08)
    g.text(bx + bw / 2, by + bh + 0.13, "60 nm FDTD leapfrog (1,547 time steps)", ha="center", va="top",
           fontsize=FONT - 0.1, fontweight="bold", color=K)

    # fields of one step on a 2 x 2 x 2 lattice (3 x 3 x 3 nodes), from a smooth analytic E
    n = 2
    def Ef(x, y, z):
        return (0.8 * np.cos(np.pi * z / 2 + 0.3) + 0.35 * np.sin(np.pi * y / 2),
                0.9 * np.sin(np.pi * x / 2 + 0.5) - 0.3 * np.cos(np.pi * z / 2),
                0.7 * np.cos(np.pi * y / 2 + 0.2) + 0.3 * np.sin(np.pi * x / 2 + 1.0))
    r1, r0 = range(n + 1), range(n)
    Ex = np.array([[[Ef(i + 0.5, j, k)[0] for k in r1] for j in r1] for i in r0])     # (n, n+1, n+1)
    Ey = np.array([[[Ef(i, j + 0.5, k)[1] for k in r1] for j in r0] for i in r1])     # (n+1, n, n+1)
    Ez = np.array([[[Ef(i, j, k + 0.5)[2] for k in r0] for j in r1] for i in r1])     # (n+1, n+1, n)
    Fx = Ez[:, 1:, :] - Ez[:, :-1, :] - Ey[:, :, 1:] + Ey[:, :, :-1]                 # faces normal to x (n+1, n, n)
    Fy = Ex[:, :, 1:] - Ex[:, :, :-1] - Ez[1:, :, :] + Ez[:-1, :, :]                 # (n, n+1, n)
    Fz = Ey[1:, :, :] - Ey[:-1, :, :] - Ex[:, 1:, :] + Ex[:, :-1, :]                 # (n, n, n+1)
    Hx, Hy, Hz = -Fx, -Fy, -Fz

    def dif(A, ax):
        """A[k] - A[k-1] along ax with zeros outside, length + 1."""
        pw = [(0, 0)] * 3
        pw[ax] = (1, 1)
        P_ = np.pad(A, pw)
        sl1 = [slice(None)] * 3
        sl0 = [slice(None)] * 3
        sl1[ax], sl0[ax] = slice(1, None), slice(None, -1)
        return P_[tuple(sl1)] - P_[tuple(sl0)]
    Gx = dif(Hz, 1) - dif(Hy, 2)       # (n, n+1, n+1)
    Gy = dif(Hx, 2) - dif(Hz, 0)       # (n+1, n, n+1)
    Gz = dif(Hy, 0) - dif(Hx, 1)       # (n+1, n+1, n)

    # 2 x 2 layout, clockwise: e (top left) -> Ce (top right) -> h (bottom right) -> C^T h - Mj (bottom left)
    P = 1.15
    xL, xR = 1.88, 3.48
    yB = by + 0.46
    yT = by + bh - 0.08 - P
    pos = [(xL, yT), (xR, yT), (xR, yB), (xL, yB)]

    ob_a, ob_b = 0.50, 0.42
    cc = P / (n * (1 + ob_a)) * 0.96

    def origin(x0, y0):
        return np.array([x0 + P / 2 - n * cc * (1 + ob_a) / 2, y0 + P / 2 - n * cc * (1 + ob_b) / 2])

    def pr(o, x, y, z=0.0):
        return (o[0] + cc * (x + ob_a * y), o[1] + cc * (ob_b * y + z))

    def depth(x, y, z):
        """0 at the front, top, right corner, 1 at the back, bottom, left one."""
        return (y + 0.35 * (n - x) + 0.35 * (n - z)) / (1.7 * n)

    def alz(x, y, z):
        dd = depth(x, y, z)
        return 1.0 - 0.55 * dd, 6.0 - dd

    def lattice(x0, y0):
        o = origin(x0, y0)
        for a in r1:
            for b in r1:
                for (p, q) in (((0, a, b), (n, a, b)), ((a, 0, b), (a, n, b)), ((a, b, 0), (a, b, n))):
                    m = (np.array(p) + np.array(q)) / 2
                    al, _ = alz(*m)
                    g.plot(*zip(pr(o, *p), pr(o, *q)), "-", color="#A3A7AF", lw=0.68, alpha=al, zorder=2.5)
        for a in r1:
            for b in r1:
                for c in r1:
                    al, _ = alz(a, b, c)
                    g.plot(*pr(o, a, b, c), "o", color=GREY_MID, ms=1.2, alpha=al, zorder=2.6)
        return o

    def arr3(o, p, q, col, lw=1.2, scale=4.0):
        m = (np.array(p) + np.array(q)) / 2
        al, zz = alz(*m)
        g.add_patch(FancyArrowPatch(pr(o, *p), pr(o, *q), arrowstyle="-|>", mutation_scale=scale, lw=lw, color=col,
                                    alpha=al, shrinkA=0, shrinkB=0, zorder=zz))

    def pdir(v):
        return cc * np.array([v[0] + ob_a * v[1], ob_b * v[1] + v[2]])

    def ring3(o, X, col, lw=1.05, L=0.16, Wd=0.07):
        """3D closed-ish curve X (cells, N x 3) with a cone head along its end tangent."""
        X = np.asarray(X, float)
        al, zz = alz(*X.mean(0))
        pts = np.array([pr(o, *x) for x in X])
        g.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=lw, alpha=al, zorder=zz, solid_capstyle="round")
        T = X[-1] - X[-2]
        T = T / np.linalg.norm(T)
        u1 = np.cross(T, [0.0, 0.0, 1.0] if abs(T[2]) < 0.9 else [1.0, 0.0, 0.0])
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(T, u1)
        tip2 = np.array(pr(o, *(X[-1] + 0.55 * L * T)))
        base2 = np.array(pr(o, *(X[-1] - 0.45 * L * T)))
        d2 = tip2 - base2
        if np.linalg.norm(d2) < 1e-6:
            return
        n2 = np.array([-d2[1], d2[0]]) / np.linalg.norm(d2)
        w = Wd * np.hypot(pdir(u1) @ n2, pdir(u2) @ n2)
        g.add_patch(Polygon([tip2, base2 + w * n2, base2 - w * n2], closed=True, fc=col, ec=col, lw=0.3,
                            alpha=al, zorder=zz + 0.01))

    def circle(c, axis, r, sign, span=300):
        """Points of an arc of radius r about axis (0, 1, 2) through c, right-handed for sign > 0."""
        e1, e2 = [(1, 2), (2, 0), (0, 1)][axis]
        t0 = 30.0
        th = np.radians(np.linspace(t0, t0 + span, 50)) * (1 if sign > 0 else -1)
        X = np.tile(np.asarray(c, float), (len(th), 1))
        X[:, e1] += r * np.cos(th)
        X[:, e2] += r * np.sin(th)
        return X

    edges = lambda AX, AY, AZ: ([((i + 0.5, j, k), 0, AX[i, j, k]) for i in r0 for j in r1 for k in r1]
                                + [((i, j + 0.5, k), 1, AY[i, j, k]) for i in r1 for j in r0 for k in r1]
                                + [((i, j, k + 0.5), 2, AZ[i, j, k]) for i in r1 for j in r1 for k in r0])
    faces = lambda AX, AY, AZ: ([((i, j + 0.5, k + 0.5), 0, AX[i, j, k]) for i in r1 for j in r0 for k in r0]
                                + [((i + 0.5, j, k + 0.5), 1, AY[i, j, k]) for i in r0 for j in r1 for k in r0]
                                + [((i + 0.5, j + 0.5, k), 2, AZ[i, j, k]) for i in r0 for j in r0 for k in r1])

    def draw_edges(x0, y0, items, col):
        o = lattice(x0, y0)
        m = max(abs(v) for _, _, v in items)
        for c, ax, v in items:
            L_ = 0.72 * v / m
            if abs(L_) < 0.12:
                continue
            p, q = np.array(c, float), np.array(c, float)
            p[ax] -= L_ / 2
            q[ax] += L_ / 2
            arr3(o, p, q, col)

    def draw_face_rings(x0, y0, items, col):
        """Circulation per face. Every face of the visible shell (top, front, right) is drawn; a hidden face
        (interior, back, left or bottom) is drawn only where its ring does not overlap a ring already drawn."""
        o = lattice(x0, y0)
        m = max(abs(v) for _, _, v in items)

        def shell(c, ax):
            return (ax == 2 and c[2] == n) or (ax == 1 and c[1] == 0) or (ax == 0 and c[0] == n)

        boxes = []

        def bbox(X):
            P_ = np.array([pr(o, *x) for x in X])
            return P_[:, 0].min(), P_[:, 0].max(), P_[:, 1].min(), P_[:, 1].max()

        def hits(b, pad=0.012):
            return any(b[0] < q[1] + pad and q[0] < b[1] + pad and b[2] < q[3] + pad and q[2] < b[3] + pad for q in boxes)

        cand = [(c, ax, v) for c, ax, v in items if shell(c, ax)]
        cand += sorted([(c, ax, v) for c, ax, v in items if not shell(c, ax)], key=lambda t: depth(*t[0]))
        for c, ax, v in cand:
            r = 0.30 * np.sqrt(abs(v) / m)
            if shell(c, ax):
                r = max(r, 0.12)          # every visible face gets a ring, weak ones small
            elif r < 0.10:
                continue
            X = circle(c, ax, r, v)
            b = bbox(X)
            if not shell(c, ax) and hits(b):
                continue
            boxes.append(b)
            ring3(o, X, col)

    def draw_face_flux(x0, y0, items, col):
        o = lattice(x0, y0)
        m = max(abs(v) for _, _, v in items)
        for c, ax, v in items:
            L_ = 0.55 * v / m
            al, zz = alz(*c)
            g.plot(*pr(o, *c), "o", color=col, ms=1.1, alpha=al, zorder=zz)
            if abs(L_) < 0.1:
                continue
            q = np.array(c, float)
            q[ax] += L_
            arr3(o, c, q, col)

    def draw_edge_rings(x0, y0, items, col):
        """Circulation around each edge, front to back: shell edges (top, front, right) first, then hidden ones;
        a ring that would overlap one already drawn in front of it is left out."""
        o = lattice(x0, y0)
        m = max(abs(v) for _, _, v in items)

        def shell(c):
            return c[0] == n or c[1] == 0 or c[2] == n

        boxes = []

        def bbox(X):
            P_ = np.array([pr(o, *x) for x in X])
            return P_[:, 0].min(), P_[:, 0].max(), P_[:, 1].min(), P_[:, 1].max()

        def hits(b, pad=0.01):
            return any(b[0] < q[1] + pad and q[0] < b[1] + pad and b[2] < q[3] + pad and q[2] < b[3] + pad for q in boxes)

        cand = sorted([t for t in items if shell(t[0])], key=lambda t: depth(*t[0]))
        cand += sorted([t for t in items if not shell(t[0])], key=lambda t: depth(*t[0]))
        for c, ax, v in cand:
            r = 0.20 * np.sqrt(abs(v) / m)
            if shell(c):
                r = max(r, 0.10)          # weak shell edges still get a small ring
            elif r < 0.09:
                continue
            X = circle(c, ax, r, v)
            b = bbox(X)
            if hits(b):
                continue
            boxes.append(b)
            ring3(o, X, col, lw=0.98, L=0.13, Wd=0.06)

    draw_edges(*pos[0], edges(Ex, Ey, Ez), EF)
    draw_face_rings(*pos[1], faces(Fx, Fy, Fz), EF)
    draw_face_flux(*pos[2], faces(Hx, Hy, Hz), HF)
    draw_edge_rings(*pos[3], edges(Gx, Gy, Gz), HF)

    # labels outside the loop: left patches on the left, right patches on the right
    fl = FONT - 0.5
    g.text(xL - 0.04, yT + P / 2, r"$\mathbf{e}^{n}$" + "\non edges", ha="right", va="center", fontsize=fl, color=K, linespacing=1.15)
    g.text(xR + P + 0.04, yT + P / 2, r"$C\mathbf{e}$" + "\ncirculation\nper face", ha="left", va="center", fontsize=fl, color=K, linespacing=1.15)
    g.text(xR + P + 0.04, yB + P / 2, r"$\mathbf{h}^{n+1/2}$" + "\nthrough faces", ha="left", va="center", fontsize=fl, color=K, linespacing=1.15)
    g.text(xL - 0.04, yB + P / 2, r"$C^\top\mathbf{h}-M\mathbf{j}$" + "\ncirculation\naround each edge", ha="right", va="center", fontsize=fl, color=K, linespacing=1.15)

    # top: exact C, left to right
    ya = yT + P / 2
    arrow(g, (xL + P + 0.03, ya), (xR - 0.03, ya), color=K, lw=0.9, scale=5.6)
    gx = (xL + P + xR) / 2
    g.text(gx, ya - 0.05, r"exact $C$" + "\n" + r"($\pm1$)", ha="center", va="top", fontsize=fl, color=K, linespacing=1.1)

    # right: Hodge N0, top to bottom
    xv = xR + P / 2
    arrow(g, (xv, yT + 0.02), (xv, yB + P - 0.02), color=K, lw=0.9, scale=5.6)
    ym = (yT + yB + P) / 2
    Nm = np.zeros((8, 8))
    for k_, v_ in ((0, 1.0), (1, 0.45), (2, 0.18)):
        Nm += np.diag(np.full(8 - k_, v_), k_) + (np.diag(np.full(8 - k_, v_), -k_) if k_ else 0)
    g.imshow(Nm, extent=(xv + 0.08, xv + 0.32, ym - 0.12, ym + 0.12), cmap="Greys", vmin=0, vmax=1.6,
             interpolation="nearest", aspect="auto", zorder=4)
    box(g, xv + 0.08, ym - 0.12, 0.24, 0.24, fc="none", ec=GREY_MID, lw=0.4, z=5)
    g.text(xv + 0.40, ym, r"Hodge $N_0$" + "\n(fixed, nonlocal)", ha="left", va="center", fontsize=fl, color=K, linespacing=1.1)

    # bottom: exact C^T, right to left
    yb = yB + P / 2
    arrow(g, (xR - 0.03, yb), (xL + P + 0.03, yb), color=K, lw=0.9, scale=5.6)
    g.text(gx, yb + 0.05, r"exact $C^\top$", ha="center", va="bottom", fontsize=fl, color=K)

    # left: learned Hodge K closes the loop, bottom to top
    xk = xL + P / 2
    kw = kh = 0.98
    kx, ky = 0.30, (yT + yB + P) / 2 - kh / 2
    kc = kx + kw / 2
    arrow(g, (xk, yB + P - 0.02), (xk, yT + 0.02), color=BLUE, lw=1.3, scale=6.2)
    arrow(g, (kx + kw + 0.02, ky + kh / 2), (xk - 0.04, ky + kh / 2), color=BLUE, lw=0.8, scale=4.8)
    box(g, kx, ky, kw, kh, fc=BLUE_PALE, ec=BLUE, lw=0.9, z=5, r=0.08)
    rng = np.random.default_rng(3)
    A = rng.random((6, 6)) * 0.35
    A = (A + A.T) / 2 + np.diag(np.full(6, 0.9))
    for k_ in range(1, 6):
        A += np.diag(np.full(6 - k_, 0.45 / k_), k_) + np.diag(np.full(6 - k_, 0.45 / k_), -k_)
    q = 0.34
    g.imshow(A, extent=(kc - q / 2, kc + q / 2, ky + kh - 0.07 - q, ky + kh - 0.07), cmap="Blues", vmin=0, vmax=1.6,
             interpolation="nearest", aspect="auto", zorder=6)
    box(g, kc - q / 2, ky + kh - 0.07 - q, q, q, fc="none", ec=GREY_MID, lw=0.4, z=7)
    g.text(kc, ky + 0.47, r"Hodge $K$", ha="center", va="center", fontsize=FONT - 0.3,
           color=BLUE, fontweight="bold", zorder=7)
    g.text(kc, ky + 0.32, r"$K = SK_0S + O$", ha="center", va="center", fontsize=FONT - 0.7, color=BLUE, zorder=7)
    g.text(kc, ky + 0.14, "dual-face flux\n" + r"$\rightarrow$ edge field $\mathbf{e}$", ha="center", va="center", fontsize=FONT - 1.1,
           color=K, linespacing=1.1, zorder=7)

    # centre of the loop: one turn = one time step
    cx, cy, rc = gx, (yT + yB + P) / 2, 0.30
    # the arc stops at the base of the head, so no line sticks out past the tip
    th_tip, th_base = np.radians(-200), np.radians(-190)
    th = np.linspace(np.radians(110), th_base, 40)
    g.plot(cx + rc * np.cos(th), cy + rc * np.sin(th), "-", color=GREY, lw=1.2, zorder=4, solid_capstyle="butt")
    arrow(g, (cx + rc * np.cos(th_base), cy + rc * np.sin(th_base)), (cx + rc * np.cos(th_tip), cy + rc * np.sin(th_tip)),
          color=GREY, lw=0.01, scale=9.0, z=4)
    g.text(cx, cy, r"$\Delta t$", ha="center", va="center", fontsize=FONT + 2.5, color=GREY)

    # staggered time axis: one turn of the loop is one step
    ty = by + 0.17
    x0, dx = 0.55, 0.66
    te = bx + bw - 0.22
    g.plot([x0 - 0.15, te - 0.05], [ty, ty], "-", color=GREY, lw=0.6, zorder=3)
    arrow(g, (te - 0.10, ty), (te, ty), color=GREY, lw=0.6, scale=4.0)
    g.text(te + 0.03, ty, r"$t$", ha="left", va="center", fontsize=FONT - 0.3, color=GREY)
    tl = [r"$\mathbf{e}^{n}$", r"$\mathbf{h}^{n+1/2}$", r"$\mathbf{e}^{n+1}$", r"$\mathbf{h}^{n+3/2}$", r"$\mathbf{e}^{n+2}$"]
    for k, lab in enumerate(tl):
        xk_ = x0 + k * dx
        col = EF if k % 2 == 0 else HF
        g.plot([xk_, xk_], [ty - 0.04, ty + 0.04], "-", color=col, lw=0.9, zorder=4)
        g.text(xk_, ty + 0.06, lab, ha="center", va="bottom", fontsize=FONT - 0.9, color=col)
    bxa, bxb = x0, x0 + 2 * dx
    g.plot([bxa, bxa, bxb, bxb], [ty - 0.07, ty - 0.11, ty - 0.11, ty - 0.07], "-", color=K, lw=0.5, zorder=4)
    g.text(bxb + 0.10, ty - 0.10, r"one turn = one step $\Delta t$, repeated 1,547 times; "
           r"$\mathbf{e}$ and $\mathbf{h}$ staggered by $\Delta t/2$", ha="left", va="center",
           fontsize=FONT - 0.7, color=K)

    # closure output into K from the left, exit field to J
    yk = by + bh + 0.24
    xin = bx + 0.08
    elbow(g, [(tx, cb - 0.005), (tx, yk), (xin, yk), (xin, ky + kh / 2), (kx - 0.02, ky + kh / 2)],
          color=BLUE, lw=1.0, scale=5.6, r=0.06, z=7)
    g.text(xin + 0.06, yk - 0.05, r"$T_o$, pole weights", ha="left", va="top", fontsize=FONT - 0.5, color=BLUE)
    ew = eh = 1.00
    ex, ey = jx - ew / 2, (yT + yB + P) / 2 - eh / 2
    ng = 24
    gu = (np.arange(ng) + 0.5) / ng * 2 - 1
    GX, GY = np.meshgrid(gu, gu)
    R2 = GX ** 2 + GY ** 2
    Fmap = np.exp(-(np.sqrt(R2) / 0.95) ** 8) * np.cos(9.0 * R2)
    g.imshow(Fmap, extent=(ex, ex + ew, ey, ey + eh), cmap="RdBu_r", vmin=-1.1, vmax=1.1, interpolation="nearest",
             origin="lower", zorder=3)
    for k in range(1, ng):
        g.plot([ex + k * ew / ng] * 2, [ey, ey + eh], "-", color="white", lw=0.25, alpha=0.6, zorder=3.2)
        g.plot([ex, ex + ew], [ey + k * eh / ng] * 2, "-", color="white", lw=0.25, alpha=0.6, zorder=3.2)
    box(g, ex, ey, ew, eh, fc="none", ec=K, lw=0.75, z=3.5)
    g.text(jx, ey - 0.05, "exit field", ha="center", va="top", fontsize=FONT - 0.5, color=K)
    g.text(jx, ey - 0.20, r"Re $E_x(x, y)$", ha="center", va="top", fontsize=FONT - 0.8, color=GREY)
    arrow(g, (bx + bw + 0.02, ey + eh / 2), (ex - 0.02, ey + eh / 2), color=K, lw=0.8, scale=5.2)
    arrow(g, (jx, ey + eh + 0.02), (jx, jb - 0.01), color=K, lw=0.8, scale=5.2)


def main():
    W, Hfig = 7.0, 6.02 + DY - SHIFT
    fig = plt.figure(figsize=(W, Hfig))
    top = fig.add_axes([0, (DY - SHIFT) / Hfig, 1, 6.02 / Hfig])
    top.set_xlim(0, W)
    top.set_ylim(0, 6.02)
    top.axis("off")

    draw_panel_a(fig, top, W, Hfig)
    draw_panel_b(top)
    draw_panel_c(top)
    d = draw_panel_d(top)
    lf = fig.add_axes([0, (LF - SHIFT) / Hfig, 1, (Hfig - LF + SHIFT) / Hfig])
    lf.set_xlim(0, W)
    lf.set_ylim(0, Hfig - LF + SHIFT)
    lf.axis("off")
    draw_panel_d_leapfrog(lf, d)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "fig1_concept_master.pdf")
    fig.savefig(OUTDIR / "fig1_concept_master.png", dpi=300)
    plt.close(fig)
    print("Saved:", OUTDIR / "fig1_concept_master.pdf")


if __name__ == "__main__":
    main()
