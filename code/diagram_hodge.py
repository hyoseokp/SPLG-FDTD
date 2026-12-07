"""Explanatory diagram of the fields and the Hodge operators on the Yee cell (Korean labels), for talks: where E and H live, the
leapfrog step as exact circulations (C, C^T) and metric maps (K, N), and what K does to one edge (S, K0, O).
Writes paper/diagrams/method_hodge.png and .pdf. usage: python diagram_hodge.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "mathtext.fontset": "cm"})
OUT = Path(__file__).resolve().parents[1] / "paper" / "diagrams"
INK, MUTED, FINE = "#1f1f1e", "#5f5e5a", "#c4c2b8"
EC, HC, PUR, PUR_BG, K0C, OC, GRAY_BG = "#185FA5", "#D85A30", "#534AB7", "#EEEDFE", "#378ADD", "#1D9E75", "#F1EFE8"
E_BG, H_BG = "#E6F1FB", "#FAECE7"

fig = plt.figure(figsize=(14.2, 7.5), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 14.2), ylim=(0, 7.5), aspect="equal")
ax.axis("off")
T = dict(fontsize=12.5, fontweight="bold", color=INK, ha="left", va="center")


def arrow(p, q, color=MUTED, lw=1.3, ms=12, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def box(x, y, w, h, lines, fc, ec, size=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=1.0))
    n = len(lines)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (n - 1 - 2 * i) * 0.5 * 0.3, t, ha="center", va="center", color=INK if i == 0 else MUTED,
                fontsize=size + (2 if i == 0 else -1.5), fontweight="bold" if i == 0 else "normal")


# ---------------------------------------------------------------- (1) where the fields live
ax.text(0.45, 7.05, "① E는 변에, H는 면에 놓인다 (Yee 셀)", **T)
F = [(0.9, 3.3), (2.7, 3.3), (2.7, 5.1), (0.9, 5.1)]
d = (0.7, 0.5)
B = [(x + d[0], y + d[1]) for x, y in F]
seg = lambda p, q, **k: ax.plot([p[0], q[0]], [p[1], q[1]], **k)
for p, q in ((F[0], B[0]), (B[0], B[1]), (B[0], B[3])):
    seg(p, q, color=FINE, lw=1.0, ls=(0, (3, 2)))
for p, q in ((F[0], F[1]), (F[1], F[2]), (F[2], F[3]), (F[3], F[0]), (F[1], B[1]), (B[1], B[2]), (F[2], B[2]), (F[3], B[3]), (B[3], B[2])):
    seg(p, q, color=INK, lw=1.2)
arrow((1.4, 3.3), (2.2, 3.3), EC, 3.0, 16)
ax.text(1.8, 3.03, "$E_x$", color=EC, fontsize=13, ha="center", va="center")
arrow((0.9, 3.8), (0.9, 4.6), EC, 3.0, 16)
ax.text(0.6, 4.2, "$E_z$", color=EC, fontsize=13, ha="center", va="center")
arrow((2.7 + 0.2 * d[0], 3.3 + 0.2 * d[1]), (2.7 + 0.85 * d[0], 3.3 + 0.85 * d[1]), EC, 3.0, 16)
ax.text(3.33, 3.38, "$E_y$", color=EC, fontsize=13, ha="center", va="center")
fc_ = (1.8, 4.2)
arrow((fc_[0] - 0.3 * d[0], fc_[1] - 0.3 * d[1]), (fc_[0] + 0.3 * d[0], fc_[1] + 0.3 * d[1]), HC, 3.0, 16)
ax.text(1.42, 4.28, "$H_y$", color=HC, fontsize=13, ha="center", va="center")
rc = (3.05, 4.45)
arrow(rc, (rc[0] + 0.62, rc[1]), HC, 3.0, 16)
ax.text(3.9, 4.45, "$H_x$", color=HC, fontsize=13, ha="center", va="center")
tc = (2.15, 5.35)
arrow(tc, (tc[0], tc[1] + 0.62), HC, 3.0, 16)
ax.text(2.42, 5.95, "$H_z$", color=HC, fontsize=13, ha="center", va="center")
for c in (fc_, rc, tc):
    ax.plot(*c, "o", color=HC, ms=3.5)
ax.plot([0.55, 0.85], [2.45, 2.45], color=EC, lw=3.0)
ax.text(1.0, 2.45, "E: 변을 따라 놓인 전기장 (변마다 값 1개)", fontsize=9.8, color=MUTED, va="center")
ax.plot([0.55, 0.85], [2.12, 2.12], color=HC, lw=3.0)
ax.text(1.0, 2.12, "H: 면을 지나는 자기장 (면마다 값 1개)", fontsize=9.8, color=MUTED, va="center")
ax.text(0.55, 1.72, "60 nm 격자에서는 이 셀 하나가 복셀 3×3×3개를 덮는다", fontsize=9.8, color=MUTED, va="center")

# ---------------------------------------------------------------- (2) one leapfrog step
ax.text(4.95, 7.05, "② 한 스텝: 회전은 정확, 호지만 근사", **T)
bw, bh = 1.75, 0.86
xl, xr, yt_, yb = 5.05, 8.0, 4.95, 2.75
box(xl, yt_, bw, bh, ["$e$", "변 위의 전기장"], E_BG, EC)
box(xr, yt_, bw, bh, ["$C\\,e$", "면 둘레의 순환"], GRAY_BG, MUTED)
box(xr, yb, bw, bh, ["$h$", "면 위의 자기장"], H_BG, HC)
box(xl, yb, bw, bh, ["$C^{T}h$", "변 둘레의 순환"], GRAY_BG, MUTED)
arrow((xl + bw + 0.06, yt_ + bh / 2), (xr - 0.06, yt_ + bh / 2), INK, 1.6, 14)
arrow((xr - 0.06, yb + bh / 2), (xl + bw + 0.06, yb + bh / 2), INK, 1.6, 14)
arrow((xr + bw / 2, yt_ - 0.06), (xr + bw / 2, yb + bh + 0.06), INK, 2.4, 16)
arrow((xl + bw / 2, yb + bh + 0.06), (xl + bw / 2, yt_ - 0.06), PUR, 3.2, 18)
mid = (xl + bw + xr) / 2
ax.text(mid, yt_ + bh / 2 + 0.2, "$C$", fontsize=12.5, color=INK, ha="center", va="center")
ax.text(mid, yb + bh / 2 - 0.22, "$C^{T}$", fontsize=12.5, color=INK, ha="center", va="center")
ax.text(xl + bw / 2 + 0.16, 4.02, "호지 $K$  (여기를 학습)", fontsize=10.8, color=PUR, fontweight="bold", va="center")
ax.text(xl + bw / 2 + 0.16, 3.74, r"$e \leftarrow e+\Delta t\,K\,(C^{T}h)$", fontsize=11, color=PUR, va="center")
ax.text(xr + bw / 2 - 0.16, 4.72, "호지 $N$  (고정 스텐실)", fontsize=10.8, color=INK, fontweight="bold", va="center", ha="right")
ax.text(xr + bw / 2 - 0.16, 4.44, r"$h \leftarrow h-\Delta t\,N\,(C\,e)$", fontsize=11, color=INK, va="center", ha="right")
# circulation icons
ix, iy, s = 5.5, 6.25, 0.21
for p, q in (((ix - s, iy - s), (ix + s, iy - s)), ((ix + s, iy - s), (ix + s, iy + s)), ((ix + s, iy + s), (ix - s, iy + s)), ((ix - s, iy + s), (ix - s, iy - s))):
    arrow(p, q, EC, 1.8, 9)
ax.plot(ix, iy, "o", color=HC, ms=5)
ax.text(ix + 0.45, iy + 0.13, "회전 $C$: 면 둘레의 E 네 개를 부호 ±1로 더한다", fontsize=9.8, color=INK, va="center")
ax.text(ix + 0.45, iy - 0.15, "계수가 ±1뿐이라 어떤 격자에서도 정확", fontsize=9.4, color=MUTED, va="center")
jx, jy = 5.5, 2.05
arrow((jx, jy - 0.26), (jx, jy + 0.28), EC, 2.2, 10)
ax.add_patch(Arc((jx, jy), 0.62, 0.3, theta1=110, theta2=70, color=HC, lw=1.8))
arrow((jx + 0.1, jy + 0.142), (jx + 0.02, jy + 0.15), HC, 1.8, 9)
ax.text(jx + 0.45, jy + 0.13, "회전 $C^{T}$: 변 둘레의 H 네 개를 부호 ±1로 더한다", fontsize=9.8, color=INK, va="center")
ax.text(jx + 0.45, jy - 0.15, "이것도 정확", fontsize=9.4, color=MUTED, va="center")
box(5.05, 0.75, 4.7, 0.72, ["격자 오차는 전부 호지(K, N)에 들어 있다", "그래서 회전은 건드리지 않고 K만 고친다"], PUR_BG, PUR, size=9.6)

# ---------------------------------------------------------------- (3) what K does to one edge
ax.text(10.25, 7.05, "③ 호지 K가 변 하나에 하는 일", **T)
gx, gy, dd = 10.45, 3.55, 0.6
P = lambda c, r: (gx + c * dd, gy + r * dd)
for r in range(5):
    seg(P(0, r), P(5, r), color=FINE, lw=0.9)
for c in range(6):
    seg(P(c, 0), P(c, 4), color=FINE, lw=0.9)
for c in range(6):
    for r in range(5):
        ax.plot(*P(c, r), "o", color=MUTED, ms=2.6)
for i, j in ((1, 0), (-1, 0), (2, 0), (-2, 0), (0, 1), (0, -1), (0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1)):
    a, b = P(2 + i, 2 + j), P(3 + i, 2 + j)
    seg((a[0] + 0.08, a[1]), (b[0] - 0.08, b[1]), color=K0C, lw=3.2, solid_capstyle="round")
for c, r in ((2, 2), (2, 1), (3, 2), (3, 1)):
    a, b = P(c, r), P(c, r + 1)
    seg((a[0], a[1] + 0.08), (b[0], b[1] - 0.08), color=OC, lw=3.2, solid_capstyle="round")
a, b = P(2, 2), P(3, 2)
arrow((a[0] + 0.03, a[1]), (b[0] - 0.01, b[1]), PUR, 4.2, 15)
ly = [2.95, 2.4, 1.85]
ax.plot([10.45, 10.8], [ly[0]] * 2, color=PUR, lw=4.0)
ax.text(10.95, ly[0], "갱신되는 변. 자기 계수 $S$ (학습)", fontsize=9.8, color=INK, va="center")
ax.plot([10.45, 10.8], [ly[1]] * 2, color=K0C, lw=3.2)
ax.text(10.95, ly[1] + 0.12, "$K_0$: 같은 방향의 이웃 변 (3차원에서 25개)", fontsize=9.8, color=INK, va="center")
ax.text(10.95, ly[1] - 0.15, "거친 격자의 수치 분산을 보정, 고정", fontsize=9.4, color=MUTED, va="center")
ax.plot([10.45, 10.8], [ly[2]] * 2, color=OC, lw=3.2)
ax.text(10.95, ly[2] + 0.12, "$O$: 같은 옥턴트의 다른 방향 변", fontsize=9.8, color=INK, va="center")
ax.text(10.95, ly[2] - 0.15, "셀 안 계면의 비등방성, 신경망이 보정", fontsize=9.4, color=MUTED, va="center")
box(10.45, 0.75, 3.3, 0.72, [r"$K = S\,K_0\,S + O$", "표준 Yee 격자에서는 대각 행렬 1/ε"], PUR_BG, PUR, size=9.6)

fig.savefig(OUT / "method_hodge.png", facecolor="white")
fig.savefig(OUT / "method_hodge.pdf", facecolor="white")
print("saved", OUT / "method_hodge.png")
