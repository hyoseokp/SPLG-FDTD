"""Fig. 1 (Master Full-Page Edition, decluttered):
High-breathing-room, minimal-text schematic combining v1 and v2 in SPECTRA-RCWA style.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import ConnectionPatch, Ellipse, FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
import numpy as np
import torch

# Paths
ROOT = Path(__file__).resolve().parents[1]
FIGDATA = ROOT / "paper" / "figdata"
OUTDIR = ROOT / "paper" / "manuscript" / "figures"
BN = ROOT / "runs_pod" / "bench_sin" / "out2" / "bench_sin_H3840.json"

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
K = "black"
LW = 0.6
LF = 0.36          # height of the time axis under the leapfrog loop
DY = 2.20 + LF     # height added for the two-row panel d; rows a-c and the CNN row move up by DY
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


def box(ax, x, y, w, h, fc="white", ec=K, lw=LW, ls="-", z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z))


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
NV = 18          # voxels per side of the zoom (0.36 um, 6 x 6 coarse cells)
VOX = 0.02


def lens_slice():
    T = json.loads((FIGDATA / "lens_table.json").read_text(encoding="utf-8"))
    L16 = next(r for r in T if r["case"] == "D10, H 1.92" and r["layers"] == 16 and r["arm"] == "learned")
    q = torch.load(ROOT / "runs_pod" / L16["path"] / "design.pt", map_location="cpu", weights_only=False)["quarter_binary"][0].numpy()
    full = np.concatenate([q[:, :, ::-1], q], 2)
    full = np.concatenate([full[:, ::-1], full], 1)
    n = full.shape[-1]
    return full[:, n // 2].astype(float), n, L16["f"]


def pick_patch(sl, n):
    """18 x 18 window on the 3-voxel lattice, right half of the lens, with the most partly filled 60 nm cells."""
    best = None
    for z0 in range(0, sl.shape[0] - NV + 1, 3):
        for x0 in range(n // 2 + 60, n // 2 + 230, 3):
            p = sl[z0:z0 + NV, x0:x0 + NV]
            fr = p.reshape(6, 3, 6, 3).mean((1, 3))
            score = ((fr > 0.05) & (fr < 0.95)).sum() + 0.01 * p.mean()
            if best is None or score > best[0]:
                best = (score, z0, x0)
    return best[1], best[2]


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
    ax.imshow(np.ma.masked_equal(sl, 0), cmap=ListedColormap([BLUE]), origin="lower",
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


def voxels(cv, p, x, y, s, alpha=1.0, fine=True):
    c = s / NV
    for i in range(NV):
        for j in range(NV):
            if p[i, j] > 0.5:
                cv.add_patch(Rectangle((x + j * c, y + i * c), c, c, fc=BLUE, ec="none", alpha=alpha, zorder=3))
    if fine:
        for k in range(NV + 1):
            cv.plot([x + k * c, x + k * c], [y, y + s], color="white" if alpha == 1 else LIGHT, lw=0.25, zorder=4)
            cv.plot([x, x + s], [y + k * c, y + k * c], color="white" if alpha == 1 else LIGHT, lw=0.25, zorder=4)


def coarse_lines(cv, x, y, s, lw=0.9, color=K):
    c = s / 6
    for k in range(7):
        cv.plot([x + k * c, x + k * c], [y, y + s], color=color, lw=lw, zorder=5)
        cv.plot([x, x + s], [y + k * c, y + k * c], color=color, lw=lw, zorder=5)


def zoom_links(fig, ax, cv, px, pz, x, y, s):
    """Marker box on the lens and two links to the zoom square."""
    w = NV * VOX
    ax.add_patch(Rectangle((px, pz), w, w, fc="none", ec=K, lw=0.6, zorder=6))
    for (a, b) in (((px, pz + w), (x, y + s)), ((px, pz), (x, y))):
        fig.add_artist(ConnectionPatch(a, b, coordsA="data", coordsB="data", axesA=ax, axesB=cv,
                                       color=GREY_MID, lw=0.45, zorder=1))


def dim(cv, x0, x1, y, label, above=True):
    cv.annotate("", xy=(x0, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="|-|", mutation_scale=1.6, lw=0.45, color=K, shrinkA=0, shrinkB=0))
    cv.text((x0 + x1) / 2, y + (0.025 if above else -0.025), label, ha="center", va="bottom" if above else "top",
            fontsize=FONT - 1.2)


def tensor_glyphs(cv, p, x, y, s):
    """Each 60 nm cell: shade by its SiN fraction and an ellipse along the interfaces inside it."""
    c = s / 6
    gz, gx = np.gradient(np.pad(p, 1, mode="edge"))
    gz, gx = gz[1:-1, 1:-1], gx[1:-1, 1:-1]
    for i in range(6):
        for j in range(6):
            b = p[3 * i:3 * i + 3, 3 * j:3 * j + 3]
            f = b.mean()
            cv.add_patch(Rectangle((x + j * c, y + i * c), c, c, fc=mix(BLUE, 1 - 0.75 * f), ec="none", zorder=3))
            G = np.array([[(gx[3*i:3*i+3, 3*j:3*j+3] ** 2).sum(), (gx * gz)[3*i:3*i+3, 3*j:3*j+3].sum()],
                          [(gx * gz)[3*i:3*i+3, 3*j:3*j+3].sum(), (gz[3*i:3*i+3, 3*j:3*j+3] ** 2).sum()]])
            ev, V = np.linalg.eigh(G)
            an = 0.0 if ev[1] < 1e-9 else min(1.0, (ev[1] - ev[0]) / (ev[1] + 1e-9))
            nrm = V[:, 1]
            ang = np.degrees(np.arctan2(nrm[1], nrm[0])) + 90.0   # long axis along the interface
            r = 0.36 * c
            cv.add_patch(Ellipse((x + (j + 0.5) * c, y + (i + 0.5) * c), 2 * r, 2 * r * (1 - 0.55 * an), angle=ang,
                                 fc="none", ec=TEAL, lw=0.55, zorder=6))


def draw_panel_a(fig, cv, W, Hfig):
    """16-layer lens to scale, and one patch of it on the 20 nm grid and on the 60 nm grid with a tensor per cell."""
    letter(cv, "a", 0.04, 5.96)
    sl, n, f_len = lens_slice()
    z0, x0 = pick_patch(sl, n)
    ax, ext = draw_lens(fig, W, Hfig, sl, n, f_len, [0.36 / W, (4.30 + DY) / Hfig, 1.12 / W, 1.56 / Hfig])
    p = sl[z0:z0 + NV, x0:x0 + NV]
    x, s = 1.80, 0.56
    yt, yb = 5.22, 4.50
    voxels(cv, p, x, yt, s)
    cv.add_patch(Rectangle((x, yt), s, s, fc="none", ec=K, lw=0.6, zorder=6))
    tensor_glyphs(cv, p, x, yb, s)
    coarse_lines(cv, x, yb, s, lw=0.6)
    zoom_links(fig, ax, cv, -ext + x0 * VOX, z0 * VOX, x, yt, s)
    cv.text(x + s / 2, yt + s + 0.03, "20 nm grid", ha="center", va="bottom", fontsize=FONT - 1.0)
    arrow(cv, (x + s / 2, yt - 0.02), (x + s / 2, yb + s + 0.02), color=TEAL, lw=0.7, scale=4.5)
    cv.text(x + s / 2 + 0.05, (yt + yb + s) / 2, "3× coarser", ha="left", va="center", fontsize=FONT - 1.0,
            color=TEAL, fontweight="bold")
    cv.text(x + s / 2, yb - 0.04, "60 nm grid, " + r"$T_o$" + " per cell\n27× fewer cells", ha="center", va="top",
            fontsize=FONT - 1.0, linespacing=1.15)


# =========================================================================
# ROW 1, PANEL (b): 3D Yee cell (minimal text, larger visual)
# =========================================================================
def draw_panel_b(canvas):
    letter(canvas, "b", 2.52, 5.96)
    cx = 3.60
    canvas.text(cx, 5.94, "Yee cell", ha="center", va="top", fontsize=FONT - 0.1, fontweight="bold", color=K)

    ox, oy = 3.00, 4.62
    a = 0.78
    dx, dy = 0.32, 0.24
    F = [(ox, oy), (ox + a, oy), (ox + a, oy + a), (ox, oy + a)]
    Bk = [(p[0] + dx, p[1] + dy) for p in F]

    for (p, q) in [(Bk[0], Bk[1]), (Bk[0], Bk[3]), (F[0], Bk[0])]:
        canvas.plot([p[0], q[0]], [p[1], q[1]], "--", color=LIGHT, lw=0.5, zorder=2)
    for (p, q) in [(F[0], F[1]), (F[1], F[2]), (F[2], F[3]), (F[3], F[0]),
                   (Bk[1], Bk[2]), (Bk[2], Bk[3]), (F[1], Bk[1]), (F[2], Bk[2]), (F[3], Bk[3])]:
        canvas.plot([p[0], q[0]], [p[1], q[1]], "-", color=GREY, lw=0.6, zorder=3)

    # Shaded 3D octant
    nx, ny = F[1]
    canvas.add_patch(Polygon([(nx, ny), (nx - 0.26, ny), (nx - 0.26, ny + 0.26), (nx, ny + 0.26)],
                             fc=mix(BLUE, 0.78), ec="none", zorder=2.5))
    canvas.add_patch(Polygon([(nx, ny), (nx + 0.12, ny + 0.09), (nx + 0.12, ny + 0.35), (nx, ny + 0.26)],
                             fc=mix(BLUE, 0.65), ec="none", zorder=2.5))
    canvas.add_patch(Polygon([(nx, ny + 0.26), (nx - 0.26, ny + 0.26), (nx - 0.14, ny + 0.35), (nx + 0.12, ny + 0.35)],
                             fc=mix(BLUE, 0.85), ec="none", zorder=2.5))

    # Electric edge vectors (blue)
    arrow(canvas, (ox + 0.02, oy), (ox + a - 0.04, oy), color=BLUE, lw=1.2, scale=6.0, z=6)
    canvas.text(ox + a / 2, oy - 0.06, r"$E_x$", ha="center", va="top", fontsize=FONT - 0.1, color=BLUE)

    arrow(canvas, (nx, ny + 0.02), (nx + dx * 0.92, ny + dy * 0.92), color=BLUE, lw=1.2, scale=6.0, z=6)
    canvas.text(nx + dx * 0.60 + 0.08, ny + dy * 0.60 - 0.06, r"$E_y$", ha="left", va="top", fontsize=FONT - 0.1, color=BLUE)

    arrow(canvas, (ox, oy + 0.02), (ox, oy + a - 0.04), color=BLUE, lw=1.2, scale=6.0, z=6)
    canvas.text(ox - 0.06, oy + a / 2, r"$E_z$", ha="right", va="center", fontsize=FONT - 0.1, color=BLUE)

    canvas.plot([nx], [ny], "o", color=BLUE, ms=3.5, zorder=7)
    canvas.text(nx - 0.13, ny + 0.13, r"$T_o$", ha="center", va="center", fontsize=FONT - 0.3, color=BLUE, fontweight="bold", zorder=6)

    # Magnetic face normals (red)
    tz_x, tz_y = ox + a / 2 + dx / 2, oy + a + dy / 2
    arrow(canvas, (tz_x, tz_y), (tz_x, tz_y + 0.25), color=RED, lw=1.15, scale=5.6, z=6)
    canvas.text(tz_x + 0.05, tz_y + 0.17, r"$H_z$", ha="left", va="center", fontsize=FONT - 0.1, color=RED)

    rx_x, rx_y = ox + a + dx / 2, oy + a / 2 + dy / 2
    arrow(canvas, (rx_x, rx_y), (rx_x + 0.25, rx_y), color=RED, lw=1.15, scale=5.6, z=6)
    canvas.text(rx_x + 0.28, rx_y, r"$H_x$", ha="left", va="center", fontsize=FONT - 0.1, color=RED)

    fy_x, fy_y = ox + a * 0.44, oy + a * 0.52
    arrow(canvas, (fy_x, fy_y), (fy_x + 0.17, fy_y + 0.12), color=RED, lw=1.15, scale=5.6, z=6)
    canvas.text(fy_x - 0.05, fy_y - 0.02, r"$H_y$", ha="right", va="center", fontsize=FONT - 0.1, color=RED)

    # Single clean caption line below cube
    canvas.text(3.60, 4.24, r"$\mathbf{E}$ on edges, $\mathbf{H}$ on faces, $T_o$ on one octant of a node",
                ha="center", va="center", fontsize=FONT - 0.65, color=GREY)


# =========================================================================
# ROW 1, PANEL (c): Action of K = S K_0 S + O on one grid edge (cleaner!)
# =========================================================================
def draw_panel_c(canvas):
    letter(canvas, "c", 4.74, 5.96)
    cx = 5.88
    canvas.text(cx, 5.94, r"$K = SK_0S + O$ on one edge",
                ha="center", va="top", fontsize=FONT - 0.1, fontweight="bold", color=K)

    gx0, gy0 = 4.94, 4.62
    gw, gh = 1.88, 1.12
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
        canvas.plot([x1, x2], [y_, y_], "-", color=BLUE_LIGHT, lw=1.8, solid_capstyle="round", zorder=3)

    ortho_edges = [
        (2, 1, 2, 2), (2, 2, 2, 3),
        (3, 1, 3, 2), (3, 2, 3, 3),
    ]
    for i1, j1, i2, j2 in ortho_edges:
        x_ = gx0 + i1 * dx
        y1, y2 = gy0 + j1 * dy + pad, gy0 + j2 * dy - pad
        canvas.plot([x_, x_], [y1, y2], "-", color=TEAL, lw=1.8, solid_capstyle="round", zorder=3.5)

    arrow(canvas, (gx0 + 2 * dx + 0.02, gy0 + 2 * dy), (gx0 + 3 * dx - 0.02, gy0 + 2 * dy),
          color=BLUE, lw=2.0, scale=6.8, z=5)

    # Crisp minimal 3-item legend
    ly = 4.46
    canvas.plot([5.02, 5.18], [ly, ly], "-", color=BLUE, lw=1.9, solid_capstyle="round")
    canvas.text(5.24, ly, r"$S$: self edge (learned)", ha="left", va="center", fontsize=FONT - 0.65, color=K)
    canvas.plot([5.02, 5.18], [ly - 0.14, ly - 0.14], "-", color=BLUE_LIGHT, lw=1.8, solid_capstyle="round")
    canvas.text(5.24, ly - 0.14, r"$K_0$: 25-pt dispersion (fixed)", ha="left", va="center", fontsize=FONT - 0.65, color=K)
    canvas.plot([5.02, 5.18], [ly - 0.28, ly - 0.28], "-", color=TEAL, lw=1.8, solid_capstyle="round")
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
    canvas.text(2.00, 3.94, "3D CNN closure (once per run; trained offline)",
                ha="center", va="top", fontsize=FONT - 0.15, fontweight="bold", color=K)
    box(canvas, 0.12, 2.22, 3.76, 1.56, fc="white", ec=BLUE, lw=0.9, z=1)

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
                  cmap=ListedColormap(["white", "#A8B8CC"]), origin="lower",
                  interpolation="nearest", aspect="auto", zorder=2)
    for k in range(1, 9):
        lw_ = 0.7 if k % 3 == 0 else 0.22
        col_ = K if k % 3 == 0 else LIGHT
        canvas.plot([vx0 + k * vsz / 9] * 2, [vy0, vy0 + vsz], "-", color=col_, lw=lw_, zorder=3 if k % 3 == 0 else 2.5)
        canvas.plot([vx0, vx0 + vsz], [vy0 + k * vsz / 9] * 2, "-", color=col_, lw=lw_, zorder=3 if k % 3 == 0 else 2.5)
    box(canvas, vx0, vy0, vsz, vsz, fc="none", ec=K, lw=0.7, z=4)
    canvas.text(vx0 + vsz / 2, vy0 - 0.08, r"20 nm voxels $\rho$", ha="center", va="top", fontsize=FONT - 0.65, color=K)

    # 1b. Parallel input stems: 4^3 conv (top) + Kottke (bottom)
    c1x, c1y, c1w, c1h = 1.13, 3.18, 0.46, 0.30
    box(canvas, c1x, c1y, c1w, c1h, fc=BLUE_PALE, ec=BLUE, lw=0.55, z=2)
    canvas.text(c1x + c1w / 2, c1y + c1h * 0.66, r"$4^3$ conv", ha="center", va="center", fontsize=FONT - 0.85, color=K, zorder=4)
    canvas.text(c1x + c1w / 2, c1y + c1h * 0.24, "stride 3", ha="center", va="center", fontsize=FONT - 1.0, color=GREY, zorder=4)

    c2x, c2y, c2w, c2h = 1.13, 2.66, 0.46, 0.30
    box(canvas, c2x, c2y, c2w, c2h, fc="#F6F6F4", ec=GREY, lw=0.55, z=2)
    canvas.text(c2x + c2w / 2, c2y + c2h / 2, "Kottke", ha="center", va="center", fontsize=FONT - 0.8, color=K, zorder=4)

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
                fc=mix(BLUE, 0.90 - 0.06 * d_k), ec=BLUE_LIGHT, lw=0.4, z=2.0 + 0.1 * (2 - d_k))
        box(canvas, bx_, ry0, rw, rh, fc=BLUE_PALE, ec=BLUE, lw=0.6, z=3)
        canvas.text(bx_ + rw / 2, ry0 + rh / 2, r"$3^3$", ha="center", va="center",
                    fontsize=FONT - 0.5, fontweight="bold", color=K, zorder=4)

        px_ = bx_ + rw + rgap * 0.63
        canvas.add_patch(Ellipse((px_, sy), 0.072, 0.072, fc="white", ec=TEAL, lw=0.6, zorder=5))
        canvas.text(px_, sy, "+", ha="center", va="center", fontsize=FONT - 1.3, fontweight="bold", color=TEAL, zorder=6)
        arrow(canvas, (bx_ + rw + 0.032, sy), (px_ - 0.038, sy), color=K, lw=0.45, scale=2.7)

        sk_x0 = bx_ - 0.030 if b_i == 0 else bx_ - rgap * 0.37
        sk_y = ry0 + rh + 0.12
        canvas.plot([sk_x0, sk_x0, px_], [sy, sk_y, sk_y], "-", color=TEAL, lw=0.6, zorder=4)
        arrow(canvas, (px_, sk_y), (px_, sy + 0.038), color=TEAL, lw=0.6, scale=3.1)

        if b_i < 3:
            arrow(canvas, (px_ + 0.038, sy), (bx_ + rw + rgap - 0.01, sy), color=K, lw=0.45, scale=2.7)

    rb_mid = rx0 + 1.5 * (rw + rgap) + rw / 2 + 0.03
    canvas.text(rb_mid, ry0 + rh + 0.16, "4 ResBlocks (64 ch)",
                ha="center", va="bottom", fontsize=FONT - 0.75, fontweight="bold", color=TEAL)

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

    box(canvas, ex0, ey0, esz, esz, fc=TEAL_PALE, ec=K, lw=0.7, z=2)
    for k in range(1, 3):
        canvas.plot([ex0 + k * esz / 3] * 2, [ey0, ey0 + esz], "-", color=TEAL, lw=0.4, alpha=0.6, zorder=2.5)
        canvas.plot([ex0, ex0 + esz], [ey0 + k * esz / 3] * 2, "-", color=TEAL, lw=0.4, alpha=0.6, zorder=2.5)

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
                                     ew_, eh_, angle=ang, fc="white", ec=TEAL, lw=0.8, zorder=4))

    canvas.text(ex0 + esz + 0.03, ey0 + esz + 0.19, r"$T_o=(L\!+\!\Delta L)(L\!+\!\Delta L)^\top\!\succeq\!0$",
                ha="right", va="bottom", fontsize=FONT - 1.05, color=TEAL)
    arrow(canvas, (ex0 + esz / 2, ey0 + esz + 0.17), (ex0 + esz / 2, ey0 + esz + 0.025),
          color=TEAL, lw=0.45, scale=3.5)
    canvas.text(ex0 + esz / 2, ey0 - 0.08, "60 nm SPD tensors", ha="center", va="top", fontsize=FONT - 0.65, color=K)

    # -----------------------------------------------------------------
    # TOP ROW, RIGHT: objective J and the adjoint back to rho (local coordinates of the top canvas)
    # -----------------------------------------------------------------
    rx, ry, rw, rh = 5.72, 2.46, 1.10, 1.08
    box(canvas, rx, ry, rw, rh, fc="white", ec=K, lw=LW, z=2)
    canvas.text(rx + rw / 2, ry + rh - 0.06, r"focus, $J$", ha="center", va="top", fontsize=FONT - 0.2, color=K, zorder=5)
    fx, fy, fw, fh = rx + 0.08, ry + 0.27, rw - 0.16, 0.50
    box(canvas, fx, fy, fw, fh, fc="white", ec=K, lw=0.45, z=3)
    wl = np.linspace(0, 1, 40)
    spec = 0.72 + 0.12 * np.sin(4.5 * wl) + 0.05 * np.cos(11 * wl)
    canvas.plot(fx + 0.03 + (fw - 0.06) * wl, fy + 0.04 + (fh - 0.08) * spec, "-", color=BLUE, lw=0.9, zorder=4)
    canvas.plot([fx + 0.03, fx + fw - 0.03], [fy + 0.04 + (fh - 0.08) * 0.78] * 2, ":", color=RED, lw=0.5, zorder=3.8)
    canvas.text(rx + rw / 2, ry + 0.07, r"51 $\lambda$", ha="center", va="bottom", fontsize=FONT - 0.6, color=GREY, zorder=5)

    ya = sy
    elbow(canvas, [(rx - 0.02, ya), (3.98, ya), (3.98, 2.31), (0.975, 2.31), (0.975, 2.605)], color=RED, lw=0.95, scale=5.5, r=0.10)
    canvas.text(2.45, 2.33, "to the voxels, through the fixed network", ha="center", va="bottom",
                fontsize=FONT - 1.0, color=RED, zorder=7)
    canvas.text((rx + 3.90) / 2, ya + 0.06, "exact discrete adjoint\n(reverse reconstruction)", ha="center", va="bottom",
                fontsize=FONT - 0.5, color=RED, linespacing=1.15)
    canvas.text((rx + 3.90) / 2, ya - 0.06, r"$\Rightarrow\ \partial J/\partial\rho$", ha="center", va="top",
                fontsize=FONT - 0.2, color=RED)
    return dict(tens_x=ex0 + esz / 2, cnn_bottom=2.22, J_x=rx + rw / 2, J_bottom=ry)


def draw_panel_d_leapfrog(g, d):
    """Bottom row of panel d: one leapfrog step as fields on a small Yee patch, arranged as a 2 x 2 loop,
    e on edges -> C e (circulation per face) -> h on faces -> C^T h - M j (flux through the dual faces pierced by the edges),
    and the learned Hodge K on the left side that closes the loop to e^{n+1}."""
    tx, cb, jx, jb = d["tens_x"], d["cnn_bottom"] + DY - LF, d["J_x"], d["J_bottom"] + DY - LF
    bx, by, bw, bh = 0.12, 1.90 - LF, 5.66, 2.22 + LF
    box(g, bx, by, bw, bh, fc="white", ec=K, lw=0.75, z=1)
    g.text(bx + bw, by + bh + 0.20, "60 nm Hodge leapfrog (1,547 time steps, fused CUDA)", ha="right", va="top",
           fontsize=FONT - 0.1, fontweight="bold", color=K)

    # fields of one step on a 2 x 2 patch (x: i, y: j), from a smooth analytic E
    n = 2
    fx = lambda u: np.sin(np.pi * (u + 0.2) / n)
    fy = lambda u: np.sin(np.pi * (u + 0.35) / n)
    Ex = np.array([[-fx(j) * 0.9 for j in range(n + 1)] for i in range(n)])         # edge (i+1/2, j)
    Ey = np.array([[fy(i) * 1.0 for j in range(n)] for i in range(n + 1)])          # edge (i, j+1/2)
    Ce = np.array([[Ex[i, j] + Ey[i + 1, j] - Ex[i, j + 1] - Ey[i, j] for j in range(n)] for i in range(n)])
    pad = np.pad(Ce, 1, mode="edge")
    Hf = -(0.6 * Ce + 0.4 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) / 4)   # nonlocal N0
    hp = np.pad(Hf, 1)
    CtHx = np.array([[hp[i + 1, j + 1] - hp[i + 1, j] for j in range(n + 1)] for i in range(n)])
    CtHy = np.array([[-(hp[i + 1, j + 1] - hp[i, j + 1]) for j in range(n)] for i in range(n + 1)])

    # 2 x 2 layout, clockwise: e (top left) -> Ce (top right) -> h (bottom right) -> C^T h - Mj (bottom left)
    P = 0.66
    xL, xR = 2.30, 4.10
    yB, yT = 2.06, 3.36
    pos = [(xL, yT), (xR, yT), (xR, yB), (xL, yB)]

    # oblique view of the patch: x to the right, y into the page, z up (all in cells)
    ob_a, ob_b = 0.45, 0.60
    cc = 0.30

    def origin(x0, y0):
        return x0 + P / 2 - n * cc * (1 + ob_a) / 2, y0 + P / 2 - n * cc * ob_b / 2

    def pr(o, x, y, z=0.0):
        return (o[0] + cc * (x + ob_a * y), o[1] + cc * (ob_b * y + z))

    def grid(x0, y0):
        o = origin(x0, y0)
        g.add_patch(Polygon([pr(o, 0, 0), pr(o, n, 0), pr(o, n, n), pr(o, 0, n)], closed=True, fc="#F1F1EE",
                            ec=GREY_MID, lw=0.5, alpha=0.6, zorder=3.5))
        for k in range(1, n):
            g.plot(*zip(pr(o, k, 0), pr(o, k, n)), "-", color=LIGHT, lw=0.4, zorder=3.6)
            g.plot(*zip(pr(o, 0, k), pr(o, n, k)), "-", color=LIGHT, lw=0.4, zorder=3.6)
        for a in range(n + 1):
            for b in range(n + 1):
                g.plot(*pr(o, a, b), "o", color=GREY_MID, ms=1.1, zorder=3.7)
        return o

    def edge_arrows(x0, y0, AX, AY, col, scl):
        o = grid(x0, y0)
        L = 0.80 / scl
        for i in range(n):
            for j in range(n + 1):
                v = AX[i, j] * L
                if abs(v) > 0.02:
                    arrow(g, pr(o, i + 0.5 - v / 2, j), pr(o, i + 0.5 + v / 2, j), color=col, lw=0.9, scale=3.6, z=6)
        for i in range(n + 1):
            for j in range(n):
                v = AY[i, j] * L
                if abs(v) > 0.02:
                    arrow(g, pr(o, i, j + 0.5 - v / 2), pr(o, i, j + 0.5 + v / 2), color=col, lw=0.9, scale=3.6, z=6)

    def head(p, q, col, z, alpha=1.0, L=0.036, Wd=0.016):
        """Filled arrowhead with its tip at q, pointing along p -> q."""
        p, q = np.asarray(p), np.asarray(q)
        d = (q - p) / np.linalg.norm(q - p)
        nn = np.array([-d[1], d[0]])
        g.add_patch(Polygon([q, q - L * d + Wd * nn, q - L * d - Wd * nn], closed=True, fc=col, ec="none",
                            alpha=alpha, zorder=z))

    def pdir(v):
        """Screen image of a 3D direction (cells)."""
        return cc * np.array([v[0] + ob_a * v[1], ob_b * v[1] + v[2]])

    def ring(o, X, col, lw, L=0.15, Wd=0.065):
        """3D curve X (cells, N x 3). The part below the grid plane is drawn behind it; the arrowhead is a cone
        along the 3D tangent at the end, drawn as its projected silhouette."""
        X = np.asarray(X, float)
        pts = np.array([pr(o, *x) for x in X])
        below = X[:, 2] < -1e-9
        k0 = 0
        for k in range(1, len(pts) + 1):
            if k == len(pts) or below[k] != below[k0]:
                seg = pts[k0:min(k + 1, len(pts))]
                al, zo = (0.95, 3.4) if below[k0] else (1.0, 6)
                g.plot(seg[:, 0], seg[:, 1], "-", color=col, lw=lw, alpha=al, zorder=zo, solid_capstyle="round")
                k0 = k
        T = X[-1] - X[-2]
        T = T / np.linalg.norm(T)
        u1 = np.cross(T, [0.0, 0.0, 1.0] if abs(T[2]) < 0.9 else [1.0, 0.0, 0.0])
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(T, u1)
        tip2 = np.array(pr(o, *(X[-1] + 0.55 * L * T)))
        base2 = np.array(pr(o, *(X[-1] - 0.45 * L * T)))
        d2 = tip2 - base2
        n2 = np.array([-d2[1], d2[0]]) / np.linalg.norm(d2)
        w = Wd * np.hypot(pdir(u1) @ n2, pdir(u2) @ n2)       # half-width of the cone's projected base
        tri = [tip2, base2 + w * n2, base2 - w * n2]
        tip = X[-1] + 0.55 * L * T
        bl = tip[2] < 0
        g.add_patch(Polygon(tri, closed=True, fc=col, ec=col, lw=0.3, alpha=0.95 if bl else 1.0,
                            zorder=3.4 if bl else 6.5))

    def face_circ(x0, y0, A, col):
        o = grid(x0, y0)
        m = np.abs(A).max()
        for i in range(n):
            for j in range(n):
                r = 0.36 * np.sqrt(abs(A[i, j]) / m)
                if r < 0.05:
                    continue
                th = np.radians(np.linspace(-50, 250, 60)) * (1 if A[i, j] > 0 else -1)
                X = [(i + 0.5 + r * np.cos(t), j + 0.5 + r * np.sin(t), 0.0) for t in th]
                ring(o, X, col, 0.8)

    def face_flux(x0, y0, A, col):
        """h on the dual edges that pierce the faces: arrows along z through the face centres."""
        o = grid(x0, y0)
        m = np.abs(A).max()
        for i in range(n):
            for j in range(n):
                v = 0.85 * A[i, j] / m
                b0 = pr(o, i + 0.5, j + 0.5)
                g.plot(*b0, "o", color=col, ms=1.4, zorder=6)
                arrow(g, b0, pr(o, i + 0.5, j + 0.5, v), color=col, lw=0.95, scale=3.8, z=6 if v > 0 else 3.4)

    def dual_flux(x0, y0, AX, AY, col, scl):
        """C^T h - M j: circulation of h around the dual face that each edge pierces, drawn as a ring around the edge."""
        o = grid(x0, y0)
        rings = [(i + 0.5, j, AX[i, j], 0) for i in range(n) for j in range(n + 1)]
        rings += [(i, j + 0.5, AY[i, j], 1) for i in range(n + 1) for j in range(n)]
        for xm, ym, a, along_y in rings:
            r = 0.21 * np.sqrt(abs(a) / scl)
            if r < 0.07:
                continue
            if along_y:      # right-handed about +y: z -> x; the arc ends on top, so the head is in front
                th = np.radians(np.linspace(30, 330, 60) if a > 0 else np.linspace(-30, -330, 60))
                X = [(xm + r * np.sin(t), ym, r * np.cos(t)) for t in th]
            else:            # right-handed about +x: y -> z
                th = np.radians(np.linspace(120, 420, 60) if a > 0 else np.linspace(60, -240, 60))
                X = [(xm, ym + r * np.cos(t), r * np.sin(t)) for t in th]
            ring(o, X, col, 0.75)

    se = max(np.abs(Ex).max(), np.abs(Ey).max())
    st = max(np.abs(CtHx).max(), np.abs(CtHy).max())
    edge_arrows(*pos[0], Ex, Ey, BLUE, se)
    face_circ(*pos[1], Ce, BLUE)
    face_flux(*pos[2], Hf, RED)
    dual_flux(*pos[3], CtHx, CtHy, RED, st)

    # labels outside the loop: left patches on the left, right patches on the right
    fl = FONT - 0.5
    g.text(xL + P / 2 - 0.50, yT + P / 2, r"$\mathbf{e}^{n}$" + "\non edges", ha="right", va="center", fontsize=fl, color=K, linespacing=1.15)
    g.text(xR + P / 2 + 0.50, yT + P / 2, r"$C\mathbf{e}$" + "\ncirculation\nper face", ha="left", va="center", fontsize=fl, color=K, linespacing=1.15)
    g.text(xR + P / 2 + 0.50, yB + P / 2, r"$\mathbf{h}^{n+1/2}$" + "\non dual edges,\nthrough faces", ha="left", va="center", fontsize=fl, color=K, linespacing=1.15)
    g.text(xL + P / 2 - 0.50, yB + P / 2, r"$C^\top\mathbf{h}-M\mathbf{j}$" + "\ncirculation\naround each edge", ha="right", va="center", fontsize=fl, color=K, linespacing=1.15)

    # top: exact C, left to right
    ya = yT + P / 2
    arrow(g, (xL + P + 0.05, ya), (xR - 0.05, ya), color=K, lw=0.9, scale=5.6)
    gx = (xL + P + xR) / 2
    Cm = np.zeros((6, 8))
    for r_, cols in enumerate([(0, 1, 3, 4), (1, 2, 4, 5), (3, 4, 6, 7), (0, 2, 5, 6), (1, 3, 6, 7), (0, 2, 4, 7)]):
        for k_, c_ in enumerate(cols):
            Cm[r_, c_] = 1 if k_ % 2 == 0 else -1
    g.imshow(Cm, extent=(gx - 0.17, gx + 0.17, ya + 0.07, ya + 0.31), cmap="RdBu_r", vmin=-1.6, vmax=1.6,
             interpolation="nearest", aspect="auto", zorder=4)
    box(g, gx - 0.17, ya + 0.07, 0.34, 0.24, fc="none", ec=GREY_MID, lw=0.4, z=5)
    g.text(gx, ya - 0.05, r"exact $C$ ($\pm1$)", ha="center", va="top", fontsize=fl, color=K)

    # right: Hodge N0, top to bottom
    xv = xR + P / 2
    arrow(g, (xv, yT - 0.04), (xv, yB + P + 0.04), color=K, lw=0.9, scale=5.6)
    ym = (yT + yB + P) / 2
    Nm = np.zeros((8, 8))
    for k_, v_ in ((0, 1.0), (1, 0.45), (2, 0.18)):
        Nm += np.diag(np.full(8 - k_, v_), k_) + (np.diag(np.full(8 - k_, v_), -k_) if k_ else 0)
    g.imshow(Nm, extent=(xv + 0.08, xv + 0.32, ym - 0.12, ym + 0.12), cmap="Greys", vmin=0, vmax=1.6,
             interpolation="nearest", aspect="auto", zorder=4)
    box(g, xv + 0.08, ym - 0.12, 0.24, 0.24, fc="none", ec=GREY_MID, lw=0.4, z=5)
    g.text(xv + 0.40, ym, r"Hodge $N_0$" + "\n(fixed, nonlocal)", ha="left", va="center", fontsize=fl, color=K, linespacing=1.1)

    # bottom: exact C^T, right to left
    yb = yB + P / 2 + 0.08
    arrow(g, (xR - 0.05, yb), (xL + P + 0.13, yb), color=K, lw=0.9, scale=5.6)
    g.text(gx, yb + 0.05, r"exact $C^\top$", ha="center", va="bottom", fontsize=fl, color=K)

    # left: learned Hodge K closes the loop, bottom to top
    xk = xL + P / 2
    kw = kh = 0.98
    kx, ky = 0.42, (yT + yB + P) / 2 - kh / 2
    kc = kx + kw / 2
    arrow(g, (xk, yB + P + 0.04), (xk, yT - 0.04), color=BLUE, lw=1.3, scale=6.2)
    arrow(g, (kx + kw + 0.02, ky + kh / 2), (xk - 0.04, ky + kh / 2), color=BLUE, lw=0.8, scale=4.8)
    box(g, kx, ky, kw, kh, fc=BLUE_PALE, ec=BLUE, lw=0.9, z=5)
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
    cx, cy, rc = gx, (yT + yB + P) / 2, 0.15
    th = np.radians(np.linspace(110, -200, 40))
    g.plot(cx + rc * np.cos(th), cy + rc * np.sin(th), "-", color=GREY, lw=0.8, zorder=4)
    arrow(g, (cx + rc * np.cos(th[-3]), cy + rc * np.sin(th[-3])), (cx + rc * np.cos(th[-1]), cy + rc * np.sin(th[-1])),
          color=GREY, lw=0.8, scale=4.0, z=4)
    g.text(cx, cy, r"$\Delta t$", ha="center", va="center", fontsize=FONT - 0.5, color=GREY)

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
        col = BLUE if k % 2 == 0 else RED
        g.plot([xk_, xk_], [ty - 0.04, ty + 0.04], "-", color=col, lw=0.9, zorder=4)
        g.text(xk_, ty + 0.06, lab, ha="center", va="bottom", fontsize=FONT - 0.9, color=col)
    bxa, bxb = x0, x0 + 2 * dx
    g.plot([bxa, bxa, bxb, bxb], [ty - 0.07, ty - 0.11, ty - 0.11, ty - 0.07], "-", color=K, lw=0.5, zorder=4)
    g.text(bxb + 0.10, ty - 0.10, r"one turn of the loop = one step $\Delta t$, repeated 1,547 times; "
           r"$\mathbf{e}$ and $\mathbf{h}$ are staggered by $\Delta t/2$", ha="left", va="center",
           fontsize=FONT - 0.7, color=K)

    # closure output into K from the left, exit field to J
    yk = by + bh + 0.24
    xin = bx + 0.10
    elbow(g, [(tx, cb - 0.005), (tx, yk), (xin, yk), (xin, ky + kh / 2), (kx - 0.02, ky + kh / 2)],
          color=BLUE, lw=1.0, scale=5.6, r=0.12, z=7)
    g.text(xin + 0.06, yk - 0.05, r"$T_o$, pole weights", ha="left", va="top", fontsize=FONT - 0.5, color=BLUE)
    # exit field to the right of the leapfrog box, then up to J
    ew = eh = 0.64
    ex, ey = jx - ew / 2, (yT + yB + P) / 2 - eh / 2
    ng = 16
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


def draw_panel_e(canvas):
    canvas.plot([0.08, 6.94], [1.74, 1.74], "-", color="#E2E4E8", lw=0.55)
    letter(canvas, "e", 0.04, 1.68)

    bx, by, bw, bh = 0.24, 0.14, 3.68, 1.44
    box(canvas, bx, by, bw, bh, fc="white", ec=K, lw=LW, z=2)

    hy = by + bh - 0.24
    canvas.text(bx + bw / 2, by + bh - 0.12, "built in for every network output",
                ha="center", va="center", fontsize=FONT - 0.2, fontweight="bold", color=K, zorder=4)
    canvas.plot([bx, bx + bw], [hy, hy], "-", color=K, lw=0.5, zorder=4)

    rows = [
        (r"$DC = 0$", "exact discrete Gauss laws"),
        (r"$\Delta\mathcal{E} = 0$", "lossless interior energy conserved"),
        (r"$T_o \preceq T_{\mathrm{vac}}$", r"capped tensors keep $\Delta t$ stable ($\rho_{\mathrm{CFL}} = 0.784$)"),
        (r"$t \leftrightarrow -t$", "time-reversible, exact adjoint"),
        (r"$M = M^\top$", "passive Lorentz poles"),
    ]
    row_h = (hy - by) / len(rows)
    for i, (sym, desc) in enumerate(rows):
        yc = hy - (i + 0.5) * row_h
        if i > 0:
            yl = hy - i * row_h
            canvas.plot([bx + 0.08, bx + bw - 0.08], [yl, yl], "-", color="#E6E6E6", lw=0.4, zorder=3)
        canvas.text(bx + 0.16, yc, sym, ha="left", va="center", fontsize=FONT - 0.35, color=BLUE, zorder=5)
        canvas.text(bx + 1.06, yc, desc, ha="left", va="center", fontsize=FONT - 0.4, color=K, zorder=5)


# =========================================================================
# ROW 3, PANEL (f): Cost relative to the 20 nm reference grid
# =========================================================================
def draw_panel_f(fig, canvas, W, Hfig):
    letter(canvas, "f", 4.18, 1.68)
    ax = fig.add_axes([5.02 / W, 0.38 / Hfig, 1.88 / W, 1.22 / Hfig])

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
    for yi, (_, v, c) in zip(y, vals):
        c = GREY_MID if c == "#D0D4DA" else c
        ax.plot([v, 1.0], [yi, yi], "-", color=c, lw=1.0, zorder=3)
        ax.plot(v, yi, "o", color=c, ms=4.0, mec=K, mew=0.4, zorder=4)
    for yi, (_, v, _) in zip(y, vals):
        ax.text(v / 1.4, yi, f"1/{1.0 / v:.3g}", va="center", ha="right",
                fontsize=FONT - 0.5, color=K, zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(0.0025, 2.0)
    ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.set_xticks([1e-2, 1e-1, 1e0])
    ax.set_yticks(y)
    ax.set_yticklabels([t for t, _, _ in vals], fontsize=FONT - 0.55)
    ax.set_xlabel("relative to 20 nm grid", fontsize=FONT - 0.3, labelpad=2)
    ax.axvline(1.0, color=GREY_MID, lw=0.5, ls=":", zorder=1)
    frame(ax)


def main():
    W, Hfig = 7.0, 6.02 + DY
    fig = plt.figure(figsize=(W, Hfig))
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, W)
    canvas.set_ylim(0, Hfig)
    canvas.axis("off")
    top = fig.add_axes([0, DY / Hfig, 1, 6.02 / Hfig])
    top.set_xlim(0, W)
    top.set_ylim(0, 6.02)
    top.axis("off")

    draw_panel_a(fig, top, W, Hfig)
    draw_panel_b(top)
    draw_panel_c(top)
    d = draw_panel_d(top)
    lf = fig.add_axes([0, LF / Hfig, 1, (Hfig - LF) / Hfig])
    lf.set_xlim(0, W)
    lf.set_ylim(0, Hfig - LF)
    lf.axis("off")
    draw_panel_d_leapfrog(lf, d)
    draw_panel_e(canvas)
    draw_panel_f(fig, canvas, W, Hfig)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / "fig1_concept_master.pdf")
    fig.savefig(OUTDIR / "fig1_concept_master.png", dpi=300)
    plt.close(fig)
    print("Saved:", OUTDIR / "fig1_concept_master.pdf")


if __name__ == "__main__":
    main()
