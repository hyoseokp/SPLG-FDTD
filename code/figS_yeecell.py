"""Supplementary figure: Yee cell with the octant of a node that carries one tensor T_o."""
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from fig1_concept_master import BLUE, EF, FONT, GREY, LIGHT, OUTDIR, RED, arrow, mix


def draw(canvas):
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

    # Electric edge vectors
    arrow(canvas, (ox + 0.02, oy), (ox + a - 0.04, oy), color=EF, lw=1.2, scale=6.0, z=6)
    canvas.text(ox + a / 2, oy - 0.06, r"$E_x$", ha="center", va="top", fontsize=FONT - 0.1, color=EF)

    arrow(canvas, (nx, ny + 0.02), (nx + dx * 0.92, ny + dy * 0.92), color=EF, lw=1.2, scale=6.0, z=6)
    canvas.text(nx + dx * 0.60 + 0.08, ny + dy * 0.60 - 0.06, r"$E_y$", ha="left", va="top", fontsize=FONT - 0.1, color=EF)

    arrow(canvas, (ox, oy + 0.02), (ox, oy + a - 0.04), color=EF, lw=1.2, scale=6.0, z=6)
    canvas.text(ox - 0.06, oy + a / 2, r"$E_z$", ha="right", va="center", fontsize=FONT - 0.1, color=EF)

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


if __name__ == "__main__":
    W, H = 2.3, 1.75
    fig = plt.figure(figsize=(W, H))
    cv = fig.add_axes([0, 0, 1, 1])
    cv.set(xlim=(2.55, 2.55 + W), ylim=(4.34, 4.34 + H))
    cv.axis("off")
    draw(cv)
    fig.savefig(OUTDIR / "figS_yeecell.pdf")
    fig.savefig(OUTDIR / "figS_yeecell.png", dpi=300)
