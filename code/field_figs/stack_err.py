"""Stack 240 at one wavelength: reference / learned 60 nm / classical 60 nm fields (top row) and their differences from
the reference (bottom row), as a still and a harmonic movie. Data and propagation are those of stack_above.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "stack_above.py").read_text(encoding="utf-8")
cut = src.index("import matplotlib  # noqa: E402")
lam_sel = 420.0
sys.argv = [sys.argv[0], "--lams", "420,450"] + sys.argv[1:]
exec(compile(src[:cut], str(HERE / "stack_above.py"), "exec"))

import matplotlib  # noqa: E402
matplotlib.rcParams["animation.ffmpeg_path"] = mu.ffmpeg_path()
from matplotlib.animation import FFMpegWriter  # noqa: E402

fs.apply()
j = lams.index(lam_sel)
lv = LAM_ALL[LI[j]]
R = F["ref"][j]
vmax = float(np.abs(R).max())
pl = nums["per_lambda"][f"{lv:g}"]
TOPROW = [("ref", "reference (Richardson 10/20 nm)", fs.INK), ("learned60", "learned 60 nm", fs.OURS),
          ("classical60", "classical 60 nm", fs.META)]


def build(movie):
    PW, PH, SH, GX = 50.0, 46.0, 13.0, 3.0
    H = 14 + PH + 1 + SH + 12 + PH + 14
    fig = fs.figure(H)
    y1 = H - 12 - PH
    y2 = y1 - 1 - SH - 12 - PH
    arts = []
    for c, (key, lab, col) in enumerate(TOPROW):
        x0 = 13 + c * (PW + GX)
        ax = fs.axes_mm(fig, x0, y1, PW, PH)
        im = ax.imshow(np.real(F[key][j]) / vmax, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                       extent=(0, PERIOD, MON, MON + a.zmax), interpolation="nearest")
        arts.append((im, F[key][j] / vmax))
        ax.set_xticks([0.4, 1.2, 2.0])
        ax.set_xticklabels([])
        ax.set_yticks([5, 6, 7])
        if c == 0:
            ax.set_ylabel("$z$ (μm)", labelpad=1)
        else:
            ax.set_yticklabels([])
        ax.set_title(lab, fontsize=fs.FS["small"], color=col, pad=2)
        dx, nat = NAT[key]
        zn = G[dx]["z_nodes"] * 1e-3
        ks = np.flatnonzero((zn >= ZS[0] - 1e-9) & (zn <= ZS[1] + 1e-9))
        sa = fs.axes_mm(fig, x0, y1 - 1 - SH, PW, SH)
        blk = nat[DI[j]][ks]
        dz = dx * 1e-3
        im2 = sa.imshow(np.real(blk) / vmax, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                        extent=(0, PERIOD, zn[ks[0]] - dz / 2, zn[ks[-1]] + dz / 2), interpolation="nearest")
        arts.append((im2, blk / vmax))
        for zl in (3.84, 4.44):
            sa.axhline(zl, color="k", lw=0.4)
        sa.set_ylim(ZS[0], ZS[1])
        sa.set_xticks([0.4, 1.2, 2.0])
        sa.set_yticks([3.84, 4.44])
        sa.set_yticklabels(["3.84", "4.44"] if c == 0 else [], fontsize=fs.FS["tiny"] - 1)
        sa.set_xticklabels([])
        sa.text(0.02, 0.06, f"{dx} nm grid samples", transform=sa.transAxes, ha="left", va="bottom",
                fontsize=fs.FS["tiny"] - 1, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.3))
        if c == 0:
            cax = fs.axes_mm(fig, 13 + 3 * (PW + GX) + 0.5, y1, 1.4, PH)
            cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
            cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
            cb.outline.set_linewidth(0.4)
    # bottom row: differences from the reference, colour range 0.3 of the top row
    sc = vmax * a.dscale
    for c, (key, lab, col) in enumerate(TOPROW[1:], start=1):
        x0 = 13 + c * (PW + GX)
        ax = fs.axes_mm(fig, x0, y2, PW, PH)
        d = F[key][j] - R
        im = ax.imshow(np.real(d) / sc, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                       extent=(0, PERIOD, MON, MON + a.zmax), interpolation="nearest")
        arts.append((im, d / sc))
        ax.set_xticks([0.4, 1.2, 2.0])
        ax.set_xticklabels(["0.4", "1.2", "2.0"])
        ax.set_xlabel("$x$ (μm)", labelpad=1)
        ax.set_yticks([5, 6, 7])
        ax.set_yticklabels([])
        ax.set_title(lab.split()[0] + " $-$ reference", fontsize=fs.FS["small"], color=col, pad=2)
        r = pl[key]["rel_l2_above_exit_window"]
        ax.text(0.5, 0.96, f"error {100 * r:.0f}%", transform=ax.transAxes, ha="center", va="top", fontsize=fs.FS["small"],
                color=col, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))
    cax = fs.axes_mm(fig, 13 + 3 * (PW + GX) + 0.5, y2, 1.4, PH)
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.set_ticklabels([f"−{a.dscale:g}", "0", f"{a.dscale:g}"])
    cb.ax.tick_params(labelsize=fs.FS["tiny"], length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    clock = fig.text(0.985, (H - 4) / H, "", ha="right", va="center", fontsize=fs.FS["small"]) if movie else None
    return fig, arts, clock


fig, _, _ = build(False)
for ext, kw in (("pdf", dict(dpi=fs.RASTER_DPI)), ("png", dict(dpi=300))):
    fig.savefig(D / f"field_stack_err_{lv:.0f}.{ext}", format=ext, **kw)
fs.plt.close(fig)
fig, arts, clock = build(True)
nfr = a.cycles * a.frames_per_cycle


def draw(k):
    ph = np.exp(-2j * np.pi * k / a.frames_per_cycle)
    for im, arr in arts:
        im.set_data(np.real(arr * ph))
    clock.set_text(f"$\\omega t$ = {k / a.frames_per_cycle:.2f} × 2π")


draw(a.frames_per_cycle // 4)
name = f"stack_s{a.seed}_err_{lv:.0f}"
fig.savefig(OUT / f"{name}_poster.png", dpi=200)
w = FFMpegWriter(fps=a.fps, codec="libx264", bitrate=-1,
                 extra_args=["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-crf", "20"])
with w.saving(fig, str(OUT / f"{name}.mp4"), 140):
    for k in range(nfr):
        draw(k)
        w.grab_frame()
print("saved", OUT / f"{name}.mp4", (OUT / f"{name}.mp4").stat().st_size / 2 ** 20, "MB")
