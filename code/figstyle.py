"""Figure style of the manuscript, matched to the NCS figures of the tiled-adjoint paper (ncs_style.py): drawn at 183 mm
in millimetre coordinates, scaled to the 180 mm print width, Arial with Computer Modern mathtext, full frames, fixed
concept colours, PDF plus 600-dpi PNG with a provenance record of every input. Output: paper/manuscript/figures."""
import hashlib
import inspect
import json
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIGDATA = ROOT / "paper" / "figdata"
PODRUNS = ROOT / "runs_pod" / "pod_fetch"
OUT = ROOT / "paper" / "manuscript" / "figures"
MM = 1 / 25.4
WIDTH_MM, PRINT_WIDTH_MM, RASTER_DPI = 183.0, 180.0, 600

# Concept colours of the colour-router paper (ml_cr_paper/paper_np2/scripts/common.py): the learned scheme takes its
# blue, conventional coarse schemes its orange, gradients its green, the 20 nm grid its purple, references its grey.
OURS, META, ADJ, HOST, REF, ERR = "#1F5FA8", "#C8372D", "#A9C3E3", "#3F3F3F", "#A6A6A6", "#C8372D"
INK, MUTED, LINE, GRID = "#000000", "#4D4D4D", "#BDBDBD", "#EEF1F4"
# Palette: learned scheme blue, classical model red, every other solver a grey
OURS_LIGHT, BAND = "#A9C3E3", "#EEF2F7"
PALE = {"ours": "#EEF4FB", "adj": "#EEF4FB", "meta": "#FBECEB", "grey": "#EEF1F4", "host": "#EEEEEE", "err": "#FBECEB"}
BLUES = ["#C6D7EC", "#8FB1DA", "#4F82C0", "#1F5FA8"]
SCHEME = {"learned": OURS, "classical": META, "k0n0": "#E58A80", "staircase": "#BDBDBD", "yee60": "#E58A80",
          "yee20": HOST, "yee10": REF, "ref": INK, "fdtdx": "#7A7A7A", "meep": "#BDBDBD", "torchfdtd": "#7A7A7A"}
COLORS = dict(SCHEME, yee="#E58A80", subpixel="#BDBDBD")
FIELD_CMAP = "Blues"                                                # white-to-blue field maps          # names used by the earlier scripts
PEND_FILL, PEND_EDGE, PEND_TEXT = "#f4f5f7", "#a9b1ba", "#6b7480"
FWD, REV = "#1a1a1a", "#2f6db3"
FS = dict(letter=9.0, title=7.0, label=7.0, tick=6.7, text=7.0, small=7.0, tiny=6.3)   # 7 pt, as Fig. 1 and the reference

INPUTS = {}
PENDING = []


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": FS["label"],
        "mathtext.fontset": "cm", "mathtext.default": "it", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.titlesize": FS["title"], "axes.labelsize": FS["label"], "axes.labelcolor": INK, "axes.edgecolor": INK,
        "axes.linewidth": 0.6, "axes.labelpad": 2.0, "axes.spines.top": True, "axes.spines.right": True,
        "xtick.top": True, "ytick.right": True,
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.35, "ytick.minor.width": 0.35,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3,
        "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 1.2, "lines.markersize": 3.0, "patch.linewidth": 0.5,
        "legend.fontsize": FS["small"], "legend.frameon": False, "legend.handlelength": 1.4,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3, "legend.handletextpad": 0.4,
        "savefig.facecolor": "white", "text.color": INK, "image.interpolation": "nearest"})


def label(ax, s):
    """Panel letter at the upper left of an axes (earlier scripts; new figures place letters in mm)."""
    ax.text(-0.18, 1.04, s, transform=ax.transAxes, fontsize=FS["letter"], fontweight="bold", va="bottom", color=INK)


def figure(height_mm, width_mm=WIDTH_MM):
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    fig.ncs_size = (width_mm, height_mm)
    return fig


def axes_mm(fig, x, y, w, h, **kw):
    """Axes placed in millimetres from the lower left corner of the figure."""
    W, H = fig.ncs_size
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, x, y, s, title=None):
    W, H = fig.ncs_size
    fig.text(x / W, y / H, s, fontsize=FS["letter"], fontweight="bold", color=INK, ha="left", va="baseline")
    if title:
        fig.text((x + 3.6) / W, y / H, title, fontsize=FS["title"], color=INK, ha="left", va="baseline")


def read_json(path):
    path = Path(path)
    raw = path.read_bytes()
    INPUTS[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8"))


def read_npz(path):
    path = Path(path)
    INPUTS[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return np.load(path, allow_pickle=False)


def read_npy(path):
    path = Path(path)
    INPUTS[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return np.load(path, allow_pickle=False)


def pending(ax, what, detail=None, fontsize=None):
    """Placeholder for a panel whose data does not exist yet. Never draws data."""
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0,rounding_size=0.03",
                                transform=ax.transAxes, facecolor=PEND_FILL, edgecolor=PEND_EDGE,
                                linewidth=0.6, linestyle=(0, (3, 2)), clip_on=False))
    ax.text(0.5, 0.56 if detail else 0.5, "pending: " + what, transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize or FS["text"], color=PEND_TEXT, wrap=True)
    if detail:
        ax.text(0.5, 0.36, detail, transform=ax.transAxes, ha="center", va="center", fontsize=FS["tiny"],
                color=PEND_TEXT, linespacing=1.25)
    PENDING.append(what)


def wl_color(nm):
    stops = [(400, "#6a3d9a"), (420, "#5e4fa2"), (450, "#2f6db3"), (470, "#1f8fbf"), (510, "#11998e"),
             (540, "#3a9a3a"), (570, "#8a9a1a"), (600, "#d08a1a"), (635, "#d0521f"), (670, "#a8251f"), (700, "#7a1414")]
    xs = np.array([s[0] for s in stops], float)
    rgb = np.array([matplotlib.colors.to_rgb(s[1]) for s in stops])
    return tuple(np.interp(nm, xs, rgb[:, k]) for k in range(3))


def to_print_width(pdf_path, png_path=None, width_mm=PRINT_WIDTH_MM, dpi=RASTER_DPI):
    """Scale the PDF page uniformly to the print width and render the PNG from the scaled page."""
    try:
        import fitz
    except ImportError:                                              # PyMuPDF missing: keep the 183 mm page
        return
    pdf_path = Path(pdf_path)
    src = fitz.open(pdf_path)
    r = src[0].rect
    s = width_mm / 25.4 * 72 / r.width
    if s < 1 - 1e-4:
        dst = fitz.open()
        page = dst.new_page(width=r.width * s, height=r.height * s)
        page.show_pdf_page(page.rect, src, 0)
        dst.set_metadata({"author": "Hyoseok Park", "title": pdf_path.stem})
        tmp = pdf_path.with_name("." + pdf_path.name + ".scaled")
        dst.save(tmp, garbage=3, deflate=True)
        dst.close()
        src.close()
        os.replace(tmp, pdf_path)
        src = fitz.open(pdf_path)
    if png_path is not None:
        src[0].get_pixmap(dpi=dpi).save(str(png_path))
    src.close()


KEEP_CASE = ("TorchFDTD", "FDTDX", "Meep", "Yee", "Richardson", "SiN", "SiO", "D4", "NA", "GPU", "H200", "RTX", "A100",
             "Kottke", "Lorentz", "Cholesky", "CNN", "FoM", "LPA", "Sellmeier", "Gaussian")


def _lower_first(t):
    s = t.get_text()
    if len(s) > 2 and s[0].isupper() and s[1].islower() and s[2].isalpha() and not s.startswith(KEEP_CASE):
        t.set_text(s[0].lower() + s[1:])


def sentence_case(fig):
    """Axis labels, axes titles and legend entries begin in lower case (reference style); names stay."""
    for ax in fig.axes:
        for t in (ax.xaxis.label, ax.yaxis.label, ax.title):
            _lower_first(t)
        leg = ax.get_legend()
        if leg:
            for t in leg.get_texts():
                _lower_first(t)
        for cb in getattr(ax, "_colorbars", []):
            _lower_first(cb.ax.yaxis.label)


def save(fig, name, notes=None):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"Author": "Hyoseok Park", "Title": name, "CreationDate": None, "ModDate": None}
    for ext, kw in (("pdf", dict(metadata=meta, dpi=RASTER_DPI)), ("png", dict(dpi=300))):
        tmp = OUT / f".{name}.tmp.{ext}"
        fig.savefig(tmp, format=ext, **kw)
        os.replace(tmp, OUT / f"{name}.{ext}")
    plt.close(fig)
    to_print_width(OUT / f"{name}.pdf", OUT / f"{name}.png")
    generator = Path(inspect.stack()[1].filename).resolve()
    record = {"figure": name, "generator": str(generator),
              "generator_sha256": hashlib.sha256(generator.read_bytes()).hexdigest(),
              "style_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "inputs": dict(INPUTS), "pending_panels": list(PENDING), "notes": notes or [],
              "scope": "Rendered from saved records or schematic geometry only. No solver was run."}
    (OUT / f"{name}_provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    INPUTS.clear()
    PENDING.clear()
    print(f"saved {OUT / name}.pdf/.png")


class Canvas:
    """Schematic axes in millimetre units, so shapes and type sizes are set at print scale."""

    def __init__(self, fig, x, y, w, h):
        self.ax = axes_mm(fig, x, y, w, h)
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.set_aspect("equal")
        self.ax.set_axis_off()

    def text(self, x, y, s, size=None, color=INK, ha="center", va="center", z=6, **kw):
        return self.ax.text(x, y, s, fontsize=size or FS["text"], color=color, ha=ha, va=va, zorder=z, **kw)

    def rbox(self, x, y, w, h, edge=INK, fill="white", lw=0.6, ls="-", r=1.2, z=1, alpha=1.0):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fill,
                                         edgecolor=edge, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha))

    def rect(self, x, y, w, h, fc="none", ec=INK, lw=0.5, z=1, **kw):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, **kw))

    def poly(self, pts, fc="none", ec=INK, lw=0.5, z=1, **kw):
        self.ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, **kw))

    def circle(self, x, y, r, fc="none", ec=INK, lw=0.5, z=1, **kw):
        self.ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, **kw))

    def line(self, xs, ys, color=INK, lw=0.6, ls="-", z=2, **kw):
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", **kw)

    def arrow(self, a, b, color=INK, lw=0.7, style="-|>", ls="-", ms=5.5, z=3, rad=0.0):
        self.ax.annotate("", xy=b, xytext=a, zorder=z,
                         arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0,
                                         mutation_scale=ms, connectionstyle=f"arc3,rad={rad}"))
