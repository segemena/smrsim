"""The house style of paper 1's result figures (figure plan Q4, DECISIONS 2026-09-20).

Every `make_<name>.py` imports this module first: it puts the repository root and
`validation/` on sys.path (the figure scripts IMPORT their scenarios, paper1/figures/
README.md), selects the Agg backend and sets the rcParams.

- Widths: Elsevier single / 1.5 / double column, 90 / 140 / 190 mm; vector PDF.
- One colour per variant through the whole paper (Okabe-Ito): 2016 blue, DCA-2020
  vermilion, US460 bluish green. Line style for model options: solid = shipped, dashed =
  the alternative. Anything that is neither (a band, a setpoint, a bound) is grey / black.
- Reference values are BLACK markers: FILLED = a printed value [P], OPEN = a value read off
  a figure [F].
- Serif text, Computer Modern math through mathtext; no usetex, no LaTeX dependency.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (ROOT, os.path.join(ROOT, "validation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1.0 / 25.4  # [in per mm]
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM  # [in]

COLOR = {"2016": "#0072B2", "DCA2020": "#D55E00", "US460": "#009E73"}
LABEL = {"2016": "2016", "DCA2020": "DCA-2020", "US460": "US460"}
GREY = "0.45"
SHIPPED, ALTERNATIVE = "-", "--"

REF_P = dict(ls="none", marker="o", ms=4.0, mfc="k", mec="k", mew=0.8, zorder=5)  # printed [P]
REF_F = dict(ls="none", marker="o", ms=4.0, mfc="none", mec="k", mew=0.8, zorder=5)  # read [F]

RC = {
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.0,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.grid": True,
    "grid.linewidth": 0.3,
    "grid.color": "0.85",
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}
plt.rcParams.update(RC)


def figure(nrows=1, ncols=1, width=W2, height=None, **kw):
    """plt.subplots at a house width [in]; the default height gives 0.72-aspect panels."""
    if height is None:
        height = 0.72 * width / ncols * nrows
    fig, ax = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False, **kw)
    return fig, ax


def panel(ax, tag, ylabel=None, xlabel=None):
    """Panel tag '(a) ...' above the upper left corner (clear of the traces), axis labels."""
    ax.set_title(tag, loc="left", pad=2.5)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)


def save(fig, name):
    """Write paper1/figures/<name>.pdf (tracked) and close the figure."""
    fig.align_ylabels()
    fig.tight_layout(pad=0.6, w_pad=0.8, h_pad=0.6)
    path = os.path.join(HERE, name + ".pdf")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))
    return path
