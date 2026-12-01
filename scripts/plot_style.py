"""One print-size style for all statistical figures in the manuscript."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 5.5  # neurips_2026.sty text width, inches; export without tight cropping.
FONT = 8
LINE = 1.0
SPINE = 0.6
GRID = "#E4E7EB"
INK = "#30343B"
COLORS = {
    "gpt": "#0072B2", "gemini": "#E69F00", "claude": "#009E73",
    "gpt54": "#56B4E9", "gemini_pro": "#D55E00", "sonnet": "#CC79A7",
}
MARKERS = {"gpt": "o", "gemini": "D", "claude": "s"}
MODELS = ["gpt", "gemini", "claude"]
LABELS = {"gpt": "GPT-4.1-mini", "gemini": "Gemini-3-Flash", "claude": "Claude 3.5 Haiku"}
RERUN_LABELS = {**LABELS, "claude": "Haiku-4.5"}
OUTCOMES = {"Completed": "#009E73", "Refused": "#E69F00", "Failed (capability)": "#6C7785"}
AUDIT = {}
# Provider logos as frozen vector paths (scripts/prepare_logos.py), drawn LOGO pt square.
LOGOS = json.loads((ROOT / "figures/data/logo_paths.json").read_text())
LOGO = 6.5


def apply_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times"], "font.size": FONT,
        "text.usetex": True, "text.latex.preamble": r"\usepackage[T1]{fontenc}",
        "axes.labelsize": FONT, "axes.titlesize": FONT, "axes.titleweight": "bold",
        "xtick.labelsize": FONT, "ytick.labelsize": FONT, "legend.fontsize": FONT,
        "figure.titlesize": FONT, "axes.linewidth": SPINE,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": SPINE, "ytick.major.width": SPINE,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": True, "axes.spines.right": True,
        "lines.linewidth": LINE, "lines.markersize": 3,
        "grid.color": GRID, "grid.linewidth": 0.4, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False,
        "legend.handlelength": 1.4, "legend.columnspacing": 1.1,
        "savefig.dpi": 300, "figure.dpi": 150, "savefig.bbox": None,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def frame(ax, grid="y"):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(SPINE)
        spine.set_color(INK)
    if grid:
        ax.grid(axis=grid)
    ax.tick_params(direction="out", pad=2)


def model_handles(rerun=False):
    labels = RERUN_LABELS if rerun else LABELS
    return [Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=labels[m]) for m in MODELS]


def condition_handles(first, second):
    return [Line2D([], [], marker="o", color=INK, linestyle="none", label=first),
            Line2D([], [], marker="o", color=INK, markerfacecolor="white",
                   linestyle="none", label=second)]


def provider(label):
    return "openai" if label.startswith("GPT") else "google" if label.startswith("Gemini") else "claude"


def add_logo(fig, label, xy, xycoords, offset_pt, size_pt=LOGO):
    """Place the provider logo for a model label, centred offset_pt (points) from xy."""
    box = DrawingArea(size_pt, size_pt, clip=False)
    for part in LOGOS[provider(label)]["parts"]:
        box.add_artist(PathPatch(MPath(np.array(part["vertices"])*size_pt, part["codes"]),
                                 facecolor=part["color"], edgecolor="none", lw=0))
    # zorder above legends (5): an anchor text inside a legend is positioned when the legend draws.
    fig.add_artist(AnnotationBbox(box, xy, xycoords=xycoords, xybox=offset_pt, boxcoords="offset points",
                                  box_alignment=(.5, .5), frameon=False, pad=0, zorder=6))


def fill_horizontal_span(fig, padding_pt=.35):
    """Align visible labels/plots to the text edges without scaling typography."""
    padding = padding_pt / 72
    for _ in range(5):
        fig.canvas.draw()
        bounds = fig.get_tightbbox(fig.canvas.get_renderer())
        delta_left = (padding-bounds.x0)/WIDTH
        delta_right = (WIDTH-padding-bounds.x1)/WIDTH
        if max(abs(delta_left),abs(delta_right))*WIDTH*72 < .02:
            break
        fig.subplots_adjust(left=fig.subplotpars.left+delta_left,
                            right=fig.subplotpars.right+delta_right)


def center_horizontal_content(fig):
    """Center the visible plot and its labels, rather than its white canvas."""
    for _ in range(4):
        fig.canvas.draw()
        bounds=fig.get_tightbbox(fig.canvas.get_renderer())
        shift=(WIDTH-bounds.x0-bounds.x1)/(2*WIDTH)
        if abs(shift)*WIDTH*72 < .02:
            break
        fig.subplots_adjust(left=fig.subplotpars.left+shift,
                            right=fig.subplotpars.right+shift)


def compact_grid(fig, axes, gap_pt=7):
    """Remove surplus space between panels while retaining label clearance."""
    nrows,ncols=axes.shape
    for _ in range(7):
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        boxes=[[ax.get_tightbbox(renderer) for ax in row] for row in axes]
        xgap=min(boxes[r][c+1].x0-boxes[r][c].x1
                 for r in range(nrows) for c in range(ncols-1))*72/fig.dpi
        ygap=min(boxes[r][c].y0-boxes[r+1][c].y1
                 for r in range(nrows-1) for c in range(ncols))*72/fig.dpi
        if max(abs(xgap-gap_pt),abs(ygap-gap_pt)) < .2:
            break
        panel=axes[0,0].get_position()
        w=panel.width*WIDTH*72
        h=panel.height*fig.get_figheight()*72
        fig.subplots_adjust(wspace=max(.05,fig.subplotpars.wspace+(gap_pt-xgap)/w),
                            hspace=max(.05,fig.subplotpars.hspace+(gap_pt-ygap)/h))
        fill_horizontal_span(fig)


def save(fig, name, directory=None, close=True):
    directory = Path(directory or ROOT / "figures")
    directory.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    # A full-width canvas keeps font sizes and stroke widths invariant in LaTeX.
    assert abs(fig.get_figwidth() - WIDTH) < 1e-9
    renderer = fig.canvas.get_renderer()
    text_sizes = set()
    # Matplotlib creates locator ticks outside the visible interval but does
    # not draw them. Their off-canvas labels are not layout defects.
    undrawn_ticks = set()
    for ax in fig.axes:
        for axis in [ax.xaxis, ax.yaxis]:
            lo, hi = sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if tick.get_loc() < lo-1e-9 or tick.get_loc() > hi+1e-9:
                    undrawn_ticks.update([tick.label1, tick.label2])
    for artist in fig.findobj(match=Text):
        if artist in undrawn_ticks or not artist.get_visible() or not artist.get_text().strip():
            continue
        bbox = artist.get_window_extent(renderer)
        text_sizes.add(artist.get_fontsize())
        if bbox.x0 < -1 or bbox.y0 < -1 or bbox.x1 > fig.bbox.width+1 or bbox.y1 > fig.bbox.height+1:
            raise ValueError(f"Text outside {name} canvas: {artist.get_text()!r}, {bbox}")
    assert text_sizes == {FONT}, (name, text_sizes)
    bounds=fig.get_tightbbox(renderer)
    AUDIT[name] = dict(width_inches=WIDTH, height_inches=fig.get_figheight(),
                       font="Times (LaTeX)", font_sizes_pt=sorted(text_sizes),
                       stroke_pt=LINE, spine_pt=SPINE, axes=len(fig.axes),
                       content_padding_pt=dict(left=bounds.x0*72,right=(WIDTH-bounds.x1)*72),
                       output_directory=str(directory.relative_to(ROOT)))
    for ext in ["pdf", "png"]:
        fig.savefig(directory / f"{name}.{ext}", facecolor="white", bbox_inches=None)
    if close:
        plt.close(fig)
