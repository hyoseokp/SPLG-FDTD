"""Explanatory diagrams of the learned coarse grid (Korean labels), for talks: (1) how the 60 nm grid sits on the 20 nm voxels, what one
node of the network sees and what it returns, (2) the closure network layer by layer. Writes paper/diagrams/method_grid.png and
method_cnn.png (and PDF). usage: python diagram_method.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "mathtext.fontset": "cm"})
OUT = Path(__file__).resolve().parents[1] / "paper" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, FINE = "#1f1f1e", "#5f5e5a", "#c4c2b8"
SIN, SIO2 = "#8f8d86", "#f6f4ee"
PUR, PUR_BG, TEAL, TEAL_BG, GRAY_BG = "#534AB7", "#EEEDFE", "#0F6E56", "#E1F5EE", "#F1EFE8"
filled = lambda c, r: 3 <= c + r <= 5 or 12 <= c + r <= 14            # two diagonal SiN bands on the 9 x 9 voxel slice


def canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h), aspect="equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, lines, fc=GRAY_BG, ec=MUTED, size=11, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=0.9))
    n = len(lines)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (n - 1 - 2 * i) * 0.5 * 0.27, t, ha="center", va="center", color=INK if (i == 0 and bold_first) else MUTED,
                fontsize=size if i == 0 else size - 1.5, fontweight="bold" if (i == 0 and bold_first) else "normal")


def arrow(ax, p, q, color=MUTED, lw=1.3, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=lw, color=color, connectionstyle=f"arc3,rad={rad}", linestyle=ls,
                                 shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ figure 1: the grids, one node, its output
fig, ax = canvas(12.4, 7.6)
T = dict(fontsize=12.5, fontweight="bold", color=INK, ha="left", va="center")
# (1) voxels and the coarse lattice
x0, yt, v = 0.55, 6.25, 0.3
ax.text(x0, 7.1, "① 20 nm 복셀 위에 60 nm 격자를 얹는다", **T)
for r in range(9):
    for c in range(9):
        ax.add_patch(Rectangle((x0 + c * v, yt - (r + 1) * v), v, v, fc=SIN if filled(c, r) else SIO2, ec=FINE, lw=0.4))
for i in range(4):
    ax.plot([x0 + 3 * v * i] * 2, [yt - 9 * v, yt], color=INK, lw=1.6)
    ax.plot([x0, x0 + 9 * v], [yt - 3 * v * i] * 2, color=INK, lw=1.6)
for i in range(4):
    for j in range(4):
        ax.plot(x0 + 3 * v * i, yt - 3 * v * j, "o", color=INK, ms=4.5)
nx, ny = x0 + 3 * v, yt - 3 * v                                         # the highlighted node (voxel corner 3, 3)
ax.plot(nx, ny, "o", color=PUR, ms=8, zorder=5)
ax.add_patch(Rectangle((nx - 2 * v, ny - 2 * v), 4 * v, 4 * v, fc="none", ec=PUR, lw=1.6, ls=(0, (4, 2)), zorder=4))
leg = [("line", FINE, 0.8, "가는 선: 20 nm 복셀 (설계 변수, 어두운 칸이 SiN)"), ("line", INK, 1.8, "굵은 선: 60 nm 격자의 변 (전기장이 놓이는 곳)"),
       ("none", INK, 0, "셀 하나 = 복셀 3×3×3개"), ("dot", INK, 0, "점: 격자 노드 (복셀 모서리에 놓임)"),
       ("dash", PUR, 1.6, "점선: 노드 하나의 입력 창 (복셀 4×4×4개)")]
for k, (kind, col, lw, txt) in enumerate(leg):
    y = 3.2 - 0.27 * k
    if kind == "none":
        ax.text(x0 + 0.48, y, txt, fontsize=9.6, color=MUTED, va="center")
        continue
    if kind == "dot":
        ax.plot(x0 + 0.17, y, "o", color=col, ms=4.5)
    else:
        ax.plot([x0, x0 + 0.34], [y, y], color=col, lw=lw, ls=(0, (4, 2)) if kind == "dash" else "-")
    ax.text(x0 + 0.48, y, txt, fontsize=9.6, color=MUTED, va="center")
# (2) the window of one node
cx, cy, V = 5.75, 4.9, 0.5
ax.text(4.65, 7.1, "② 노드 하나가 보는 것", **T)
for r in range(1, 5):
    for c in range(1, 5):
        ax.add_patch(Rectangle((cx + (c - 3) * V, cy - (r - 2) * V), V, V, fc=SIN if filled(c, r) else SIO2, ec=FINE, lw=0.6))
ax.add_patch(Rectangle((cx - 2 * V, cy - 2 * V), 4 * V, 4 * V, fc="none", ec=PUR, lw=1.8, ls=(0, (4, 2)), zorder=4))
for sx in (-1, 1):
    for sy in (-1, 1):
        ax.add_patch(Rectangle((cx if sx > 0 else cx - 1.5 * V, cy if sy > 0 else cy - 1.5 * V), 1.5 * V, 1.5 * V, fc=TEAL, alpha=0.22, ec="none", zorder=3))
        ax.add_patch(Rectangle((cx if sx > 0 else cx - 1.5 * V, cy if sy > 0 else cy - 1.5 * V), 1.5 * V, 1.5 * V, fc="none", ec=TEAL, lw=1.3, zorder=5))
ax.plot(cx, cy, "o", color=PUR, ms=9, zorder=6)
ax.plot([nx + 2 * v, cx - 2 * V], [ny + 2 * v, cy + 2 * V], color=PUR, lw=0.7, ls=(0, (2, 2)))
ax.plot([nx + 2 * v, cx - 2 * V], [ny - 2 * v, cy - 2 * V], color=PUR, lw=0.7, ls=(0, (2, 2)))
ax.text(cx, cy - 2 * V - 0.22, "초록 칸: 옥턴트 (노드 주변 30 nm, 3차원에서는 8개)", fontsize=9.6, color=TEAL, ha="center", va="center")
box(ax, 4.45, 2.72, 2.6, 0.62, ["입력 A  복셀 창", "4×4×4 = 64개 값"], fc=PUR_BG, ec=PUR, size=10.5)
box(ax, 4.45, 1.98, 2.6, 0.62, ["입력 B  고전(서브픽셀 평활화) 텐서", "옥턴트 8 × 성분 6 = 48개 값"], fc=GRAY_BG, ec=MUTED, size=10.5)
# CNN
box(ax, 7.55, 4.55, 1.15, 0.7, ["3D CNN", "노드마다"], fc=PUR_BG, ec=PUR, size=11.5)
arrow(ax, (cx + 2 * V + 0.12, cy), (7.5, cy), color=PUR)
arrow(ax, (8.75, cy), (9.25, cy), color=PUR)
# (3) the output
ox, oy, Q = 10.55, 4.9, 0.75
ax.text(9.3, 7.1, "③ 출력: 옥턴트마다 텐서", **T)
el = {(1, 1): (0.56, 0.3, 40, 0.5, 0.36, 28), (-1, 1): (0.5, 0.26, -35, 0.46, 0.3, -48), (-1, -1): (0.46, 0.4, 10, 0.42, 0.42, 0), (1, -1): (0.56, 0.5, 60, 0.5, 0.5, 0)}
for (sx, sy), (a1, b1, t1, a2, b2, t2) in el.items():
    qx, qy = ox + sx * Q / 2, oy + sy * Q / 2
    ax.add_patch(Rectangle((ox if sx > 0 else ox - Q, oy if sy > 0 else oy - Q), Q, Q, fc=TEAL_BG, ec=TEAL, lw=1.1))
    ax.add_patch(Ellipse((qx, qy), a2, b2, angle=t2, fc="none", ec=MUTED, lw=1.1, ls=(0, (3, 2))))
    ax.add_patch(Ellipse((qx, qy), a1, b1, angle=t1, fc="none", ec=PUR, lw=1.8))
for dx, dy, lab in ((1, 0, "$E_x$ 변"), (0, 1, "$E_y$ 변")):
    arrow(ax, (ox, oy), (ox + dx * 1.42, oy + dy * 1.42), color=INK, lw=2.0)
    ax.plot(ox + dx * 1.5, oy + dy * 1.5, "o", color=INK, ms=5)
    ax.text(ox + dx * 1.5 + (0.05 if dx else 0.12), oy + dy * 1.5 + (0.2 if dx else 0.02), lab, fontsize=10.5, color=INK, ha="center" if dx else "left", va="center")
ax.plot(ox, oy, "o", color=PUR, ms=9, zorder=6)
ax.add_patch(Ellipse((9.48, 3.2), 0.34, 0.2, angle=20, fc="none", ec=MUTED, lw=1.1, ls=(0, (3, 2))))
ax.text(9.75, 3.2, "고전 텐서 (계면 방향만 반영)", fontsize=9.6, color=MUTED, va="center")
ax.add_patch(Ellipse((9.48, 2.9), 0.34, 0.2, angle=35, fc="none", ec=PUR, lw=1.8))
ax.text(9.75, 2.9, "신경망이 보정한 텐서", fontsize=9.6, color=PUR, va="center")
ax.text(9.32, 2.45, "텐서 하나가 그 옥턴트로 나가는\n세 변 ($E_x$, $E_y$, $E_z$)의 계수가 된다", fontsize=9.6, color=MUTED, va="center", linespacing=1.5)
# (4) assembly and time stepping
ax.plot([0.55, 11.85], [1.62, 1.62], color=FINE, lw=0.8)
ax.text(0.55, 1.32, "④ 텐서로 60 nm 격자의 계수(호지 연산자)를 조립하고, 그 계수로 시간 전진", **T)
bx = [0.55, 3.45, 6.35, 9.25]
txt = [["옥턴트 텐서를 변에 모은다", r"$K_{loc}=\sum_o \frac{1}{8}\,P_o^{T}\,T_o\,P_o$"], ["대각과 비대각으로 나눈다", r"대각 $\rightarrow S^2$,  비대각 $\rightarrow O$"],
       ["분산 보정 스텐실을 끼운다", r"$K = S\,K_0\,S + O$"], ["60 nm 격자에서 1,547 스텝", r"$e \leftarrow e+\Delta t\,K\,(C^{T}h-\cdots)$"]]
for k, (x, t) in enumerate(zip(bx, txt)):
    box(ax, x, 0.28, 2.6, 0.78, t, fc=TEAL_BG if k == 3 else GRAY_BG, ec=TEAL if k == 3 else MUTED, size=10.5)
    if k < 3:
        arrow(ax, (x + 2.66, 0.67), (x + 2.86, 0.67))
fig.savefig(OUT / "method_grid.png", facecolor="white")
fig.savefig(OUT / "method_grid.pdf", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ figure 2: the closure network
fig, ax = canvas(14.2, 6.3)
ax.text(0.5, 5.9, "폐쇄 신경망 (3D CNN): 20 nm 복셀에서 60 nm 노드의 텐서 보정값까지", **T)
# input A: voxel volume
gx, gy, g = 0.6, 3.55, 0.165
for i in range(10):
    ax.plot([gx + g * i] * 2, [gy, gy + 9 * g], color=FINE, lw=0.6)
    ax.plot([gx, gx + 9 * g], [gy + g * i] * 2, color=FINE, lw=0.6)
for r in range(9):
    for c in range(9):
        if filled(c, r):
            ax.add_patch(Rectangle((gx + c * g, gy + (8 - r) * g), g, g, fc=SIN, ec="none"))
ax.add_patch(Rectangle((gx, gy), 9 * g, 9 * g, fc="none", ec=MUTED, lw=1.0))
ax.text(gx + 4.5 * g, gy + 9 * g + 0.2, "입력 A  복셀", fontsize=11, fontweight="bold", color=INK, ha="center")
ax.text(gx + 4.5 * g, gy - 0.2, "20 nm 격자, 복셀당 값 1개", fontsize=9.3, color=MUTED, ha="center")
# input B: classical tensors on the nodes
hx, hy, hh = 0.6, 0.95, 0.495
for i in range(4):
    ax.plot([hx + hh * i] * 2, [hy, hy + 3 * hh], color=INK, lw=1.2)
    ax.plot([hx, hx + 3 * hh], [hy + hh * i] * 2, color=INK, lw=1.2)
    for j in range(4):
        ax.plot(hx + hh * i, hy + hh * j, "o", color=INK, ms=4)
ax.text(hx + 1.5 * hh, hy + 3 * hh + 0.2, "입력 B  고전 텐서", fontsize=11, fontweight="bold", color=INK, ha="center")
ax.text(hx + 1.5 * hh, hy - 0.2, "60 nm 노드, 48채널", fontsize=9.3, color=MUTED, ha="center")
# first layer
box(ax, 2.75, 3.85, 1.95, 0.9, ["4×4×4 합성곱, 보폭 3", "20 nm 복셀 → 60 nm 노드", "64채널"], fc=PUR_BG, ec=PUR, size=10.2)
box(ax, 2.75, 1.25, 1.95, 0.9, ["1×1×1 합성곱", "48 → 64채널"], fc=PUR_BG, ec=PUR, size=10.2)
arrow(ax, (gx + 9 * g + 0.12, 4.3), (2.7, 4.3))
arrow(ax, (hx + 3 * hh + 0.12, 1.7), (2.7, 1.7))
sx_, sy_ = 5.35, 3.0
ax.add_patch(plt.Circle((sx_, sy_), 0.17, fc="white", ec=INK, lw=1.2))
ax.text(sx_, sy_ - 0.008, "+", fontsize=14, ha="center", va="center", color=INK)
arrow(ax, (4.75, 4.3), (sx_ - 0.1, sy_ + 0.17), rad=-0.25)
arrow(ax, (4.75, 1.7), (sx_ - 0.1, sy_ - 0.17), rad=0.25)
ax.text(sx_ + 0.42, sy_ - 0.2, "GELU", fontsize=9.3, color=MUTED, ha="center")
# residual blocks
rx = [6.0, 7.45, 8.9, 10.35]
for k, x in enumerate(rx):
    box(ax, x, 2.4, 1.15, 1.2, ["3×3×3", "합성곱", "64채널, GELU"], fc=PUR_BG, ec=PUR, size=10.5)
    arrow(ax, (x - (0.48 if k == 0 else 0.3), 3.0), (x - 0.04, 3.0))
    ax.plot([x - 0.1, x - 0.1, x + 1.25], [3.0, 3.82, 3.82], color=TEAL, lw=1.0)
    arrow(ax, (x + 1.25, 3.82), (x + 1.25, 3.06), lw=1.0, color=TEAL)
    ax.text(x + 0.575, 4.02, "건너뛰기 연결 (+)", fontsize=8.6, color=TEAL, ha="center")
ax.text(8.75, 4.48, "잔차 블록 4개: 이웃 노드와 정보를 주고받는다 (60 nm 격자 위에서)", fontsize=10.3, color=INK, ha="center")
# head and outputs
arrow(ax, (11.5, 3.0), (11.76, 3.0))
box(ax, 11.8, 2.55, 1.0, 0.9, ["1×1×1", "합성곱"], fc=PUR_BG, ec=PUR, size=10.5)
box(ax, 11.55, 4.15, 2.45, 0.95, ["출력 48채널", "옥턴트 8 × 텐서 성분 6", "Cholesky 인자의 보정값"], fc=TEAL_BG, ec=TEAL, size=10.2)
box(ax, 11.55, 0.95, 2.45, 0.8, ["출력 3채널", "분산 폴 가중치 보정 (x, y, z 변)"], fc=TEAL_BG, ec=TEAL, size=10.2)
arrow(ax, (12.3, 3.5), (12.3, 4.1))
ax.text(12.78, 5.6, r"$T' = (L+\Delta L)(L+\Delta L)^{T}$", fontsize=10.5, color=TEAL, ha="center", va="center")
ax.text(12.78, 5.32, "어떤 출력이든 양의 준정부호", fontsize=9.3, color=TEAL, ha="center", va="center")
arrow(ax, (12.3, 2.5), (12.3, 1.8))
# receptive field and facts
px, py = 6.0, 1.25
for i in range(9):
    ax.plot(px + 0.36 * i, py, "o", color=PUR if i == 4 else INK, ms=7 if i == 4 else 4.5)
ax.plot([px, px + 0.36 * 8], [py - 0.22] * 2, color=MUTED, lw=0.9)
ax.plot([px] * 2, [py - 0.28, py - 0.16], color=MUTED, lw=0.9)
ax.plot([px + 0.36 * 8] * 2, [py - 0.28, py - 0.16], color=MUTED, lw=0.9)
ax.text(px + 0.36 * 4, py - 0.47, "한 노드의 출력이 보는 범위: 9노드, 약 560 nm", fontsize=9.6, color=MUTED, ha="center")
ax.text(px + 0.36 * 4, py + 0.33, "수용 영역", fontsize=10.3, color=INK, ha="center", fontweight="bold")
ax.text(0.5, 0.28, "매개변수 453,171개  ·  시뮬레이션당 한 번만 실행  ·  출력층은 0으로 초기화해 학습 전에는 고전 모델과 같다", fontsize=9.8, color=MUTED, va="center")
fig.savefig(OUT / "method_cnn.png", facecolor="white")
fig.savefig(OUT / "method_cnn.pdf", facecolor="white")
plt.close(fig)
print("saved", OUT / "method_grid.png", OUT / "method_cnn.png")
