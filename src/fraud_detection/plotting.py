"""Chart style shared by the notebooks: colours, labels, no unnecessary borders.

Each colour always means the same thing: one per model; orange for fraud, blue for genuine.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # distinguishable with colour blindness
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
MODEL_COLORS = {"logistic_regression": BLUE, "random_forest": ORANGE, "xgboost": AQUA}


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": NEUTRAL,
            "axes.labelcolor": MUTED,
            "axes.titlelocation": "left",
            "axes.titlesize": 12,
            "axes.titlepad": 12,
            "axes.titlecolor": INK,
            "axes.axisbelow": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 2,
            "lines.markersize": 7,
            "legend.frameon": False,
        }
    )


def label_bars(ax, fmt: str = "{:.2f}") -> None:
    """Write the value at the end of every bar (vertical or horizontal)."""
    for container in ax.containers:
        values = container.datavalues
        ax.bar_label(
            container, labels=[fmt.format(v) for v in values], padding=3, color=INK, fontsize=9
        )
    ax.margins(**({"y": 0.12} if container.orientation == "vertical" else {"x": 0.12}))


def reference_line(ax, value: float, label: str, horizontal: bool = True, ha: str = "left") -> None:
    """Grey reference line with a label. ha (vertical lines only) puts the label right or left of it."""
    if horizontal:
        ax.axhline(value, color=MUTED, lw=1)
        ax.annotate(
            label,
            (1, value),
            xycoords=("axes fraction", "data"),
            xytext=(0, 3),
            textcoords="offset points",
            ha="right",
            va="bottom",
            color=MUTED,
            fontsize=9,
        )
    else:
        ax.axvline(value, color=MUTED, lw=1)
        ax.annotate(
            label,
            (value, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3 if ha == "left" else -3, 0),
            textcoords="offset points",
            ha=ha,
            va="top",
            color=MUTED,
            fontsize=9,
        )
