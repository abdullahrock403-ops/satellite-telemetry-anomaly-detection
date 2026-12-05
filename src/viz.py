"""Shared plot style: thin marks, recessive grid, fixed colours per class and split."""
import matplotlib

import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

NORMAL = "#2a78d6"    # blue  - nominal telemetry
ANOMALY = "#d6392e"   # red   - anomalies (also used for highlights in the dashboard)
TRAIN = "#2a78d6"
TEST = "#eb6834"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "font.size": 9, "lines.linewidth": 1.4, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})

__all__ = ["plt", "matplotlib", "SURFACE", "INK", "INK_2", "GRID",
           "NORMAL", "ANOMALY", "TRAIN", "TEST"]
