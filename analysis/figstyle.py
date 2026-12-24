"""Shared figure style for the LRE submission (Springer artwork guidelines).

- Sans-serif lettering (Arial; Liberation Sans is metric-identical when Arial is absent)
- 8-9 pt text at final size, lines >= 0.75 pt
- Okabe-Ito colour-blind-safe palette, always paired with marker shapes or hatches
- Widths: 174 mm (full page) or 84 mm (single column); no titles inside figures
"""
import matplotlib as mpl

MM = 1 / 25.4
FULL = 174 * MM
HALF = 84 * MM

OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
    "grey": "#7F7F7F",
}

# model family -> (colour, marker)
FAMILY = {
    "Fine-tuned encoder": (OI["blue"], "D"),
    "Lexical (TF-IDF)": (OI["orange"], "o"),
    "Neural (from scratch)": (OI["green"], "s"),
    "Frozen encoder": (OI["purple"], "^"),
    "Few-shot LLM": (OI["vermillion"], "*"),
    "Baseline": (OI["grey"], "x"),
}


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.linewidth": 0.4,
        "grid.color": "#D0D0D0",
        "legend.frameon": False,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(fig, path_stem):
    """Write EPS (submission), PDF (LaTeX preview) and 600-dpi TIFF copies."""
    fig.savefig(path_stem + ".eps", format="eps")
    fig.savefig(path_stem + ".pdf", format="pdf")
    fig.savefig(path_stem + ".tif", format="tiff", dpi=600,
                pil_kwargs={"compression": "tiff_lzw"})
