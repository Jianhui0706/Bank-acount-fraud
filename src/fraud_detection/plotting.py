"""Notebook 共用的画图样式：配色、中文字体、去掉多余的边框。

每种颜色固定代表一样东西：三种模型各一种颜色；欺诈用橙色，正常用蓝色。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib import font_manager

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # 前三个颜色色盲也能分清
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
MODEL_COLORS = {"logistic_regression": BLUE, "random_forest": ORANGE, "xgboost": AQUA}
# Mac、Windows、Linux 上常见的中文字体，用电脑里有的那个
CHINESE_FONTS = (
    "PingFang SC",
    "Heiti SC",
    "Arial Unicode MS",
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
)


def use_style() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.sans-serif": [*[f for f in CHINESE_FONTS if f in installed], "DejaVu Sans"],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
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
    """在每根柱子的末端写上数值（竖的、横的都可以）。"""
    for container in ax.containers:
        values = container.datavalues
        ax.bar_label(
            container, labels=[fmt.format(v) for v in values], padding=3, color=INK, fontsize=9
        )
    ax.margins(**({"y": 0.12} if container.orientation == "vertical" else {"x": 0.12}))


def reference_line(ax, value: float, label: str, horizontal: bool = True, ha: str = "left") -> None:
    """灰色参照线，线旁边写说明。ha 只对竖线有用：说明放在线的右边（left）还是左边（right）。"""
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
