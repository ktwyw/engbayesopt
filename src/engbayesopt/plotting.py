"""Publication figure style shared across all notebooks, gallery scripts, and animations.

Follows the house visual design of the Computational Rheology trilogy, ``sheet-die-design``,
``melt-printing``, and ``polyphys``: boxed four-spine axes (1.0 pt), inward major and minor ticks on
all four sides, frameless legends, constrained layout, bold in-axes ``(a)``, ``(b)`` panel labels,
at most two panels per row, and the 14-stop diverging palette adapted from
Josey, S. A. et al., Nature 636, 635-639 (2024), https://doi.org/10.1038/s41586-024-08368-y.
"""

from __future__ import annotations

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

# 14-stop diverging RGB palette adapted from Josey, S. A. et al., Nature 636, 635-639 (2024)
# (cool plum -> indigo -> cobalt -> cerulean -> pale ice -> pale peach -> coral -> crimson -> carmine).
JOSEY_RGB = (
    (128, 46, 128),  # 0  plum
    (89, 51, 115),  # 1  deep violet
    (77, 51, 153),  # 2  indigo
    (77, 102, 179),  # 3  cobalt blue
    (77, 153, 191),  # 4  cerulean
    (153, 204, 230),  # 5  sky blue
    (224, 236, 243),  # 6  pale ice
    (251, 229, 216),  # 7  pale peach
    (251, 204, 180),  # 8  soft apricot
    (245, 170, 137),  # 9  salmon peach
    (228, 128, 102),  # 10 warm coral
    (208, 85, 72),  # 11 vermilion
    (184, 37, 49),  # 12 crimson
    (153, 26, 38),  # 13 deep carmine
)

JOSEY_COLORS = tuple(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in JOSEY_RGB)

JOSEY_CMAP = LinearSegmentedColormap.from_list(
    "josey2024",
    [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in JOSEY_RGB],
    N=256,
)
if "josey2024" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP, name="josey2024")

COLORS = {
    "plum": JOSEY_COLORS[0],  # #802e80
    "violet": JOSEY_COLORS[1],  # #593373
    "indigo": JOSEY_COLORS[2],  # #4d3399
    "cobalt": JOSEY_COLORS[3],  # #4d66b3
    "cerulean": JOSEY_COLORS[4],  # #4d99bf
    "sky": JOSEY_COLORS[5],  # #99cce6
    "ice": JOSEY_COLORS[6],  # #e0ecf3  (shaded bands / light fills)
    "peach": JOSEY_COLORS[7],  # #fbe5d8  (shaded bands / light fills)
    "apricot": JOSEY_COLORS[8],  # #fbccb4
    "salmon": JOSEY_COLORS[9],  # #f5aa89
    "coral": JOSEY_COLORS[10],  # #e48066
    "vermilion": JOSEY_COLORS[11],  # #d05548
    "crimson": JOSEY_COLORS[12],  # #b82531
    "carmine": JOSEY_COLORS[13],  # #991a26
}

LINE_CYCLE = (
    COLORS["cobalt"],
    COLORS["crimson"],
    COLORS["cerulean"],
    COLORS["coral"],
    COLORS["plum"],
    COLORS["carmine"],
    COLORS["indigo"],
    COLORS["vermilion"],
)

_ORDERED = {
    1: (COLORS["cobalt"],),
    2: (COLORS["cobalt"], COLORS["crimson"]),
    3: (COLORS["indigo"], COLORS["cerulean"], COLORS["crimson"]),
    4: (COLORS["indigo"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    5: (COLORS["plum"], COLORS["cobalt"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    6: (
        COLORS["plum"],
        COLORS["indigo"],
        COLORS["cerulean"],
        COLORS["salmon"],
        COLORS["vermilion"],
        COLORS["carmine"],
    ),
}

__all__ = [
    "COLORS",
    "JOSEY_CMAP",
    "JOSEY_COLORS",
    "JOSEY_RGB",
    "LINE_CYCLE",
    "figure",
    "palette",
    "panel_label",
    "slope_triangle",
    "use_style",
]


def palette(n: int) -> list[str]:
    """Return ``n`` high-contrast hex colors ordered cool-to-warm along the Josey 2024 colormap."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if n in _ORDERED:
        return list(_ORDERED[n])
    n_cool = n // 2
    n_warm = n - n_cool
    ts = [0.35 * i / max(1, n_cool - 1) for i in range(n_cool)] + [
        0.74 + 0.26 * i / max(1, n_warm - 1) for i in range(n_warm)
    ]
    return [mpl.colors.to_hex(JOSEY_CMAP(float(t))) for t in ts]


def use_style() -> None:
    """Configure Matplotlib with boxed axes, inward 4-side ticks, constrained layout, and Josey 2024 colors."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "figure.constrained_layout.use": True,
            "axes.prop_cycle": cycler(color=LINE_CYCLE),
            "image.cmap": "josey2024",
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.linewidth": 1.0,
            "axes.grid": False,
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2,
            "ytick.minor.size": 2,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "mathtext.fontset": "dejavusans",
        }
    )


def panel_label(ax, text: str, x: float = 0.03, y: float = 0.95, **kw) -> None:
    """Place a bold panel label such as ``'(a)'`` or ``'(b)'`` inside the axes."""
    ha = kw.pop("ha", "left")
    va = kw.pop("va", "top")
    fontweight = kw.pop("fontweight", "bold")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontweight=fontweight, **kw)


def slope_triangle(
    ax,
    x0: float,
    y0: float,
    slope: float,
    width_decades: float = 0.45,
    label: str | None = None,
    above: bool = False,
    color: str = "#555555",
) -> None:
    """Draw a compact power-law slope triangle on log-log axes anchored at ``(x0, y0)``."""
    x1 = x0 * (10.0**width_decades)
    y1 = y0 * (10.0 ** (slope * width_decades))
    tx = math.sqrt(x0 * x1)
    if above:
        if slope >= 0.0:
            xs = [x0, x0, x1, x0]
            ys = [y0, y1, y1, y0]
            y_leg = y1
        else:
            xs = [x0, x1, x1, x0]
            ys = [y0, y0, y1, y0]
            y_leg = y0
        dy_pt, va = 3.5, "bottom"
    else:
        if slope >= 0.0:
            xs = [x0, x1, x1, x0]
            ys = [y0, y0, y1, y0]
            y_leg = y0
        else:
            xs = [x0, x0, x1, x0]
            ys = [y0, y1, y1, y0]
            y_leg = y1
        dy_pt, va = -3.5, "top"
    ax.plot(xs, ys, "-", color=color, lw=1.0, zorder=2)
    if label is not None:
        ax.annotate(
            label,
            xy=(tx, y_leg),
            xytext=(0.0, dy_pt),
            textcoords="offset points",
            color=color,
            fontsize=8.5,
            ha="center",
            va=va,
        )


def figure(nrows: int = 1, ncols: int = 1, width: float = 6.6, height: float = 2.8, **kw):
    """Return ``(fig, axes)`` in the book's standard publication size (at most 2 panels per row)."""
    if ncols > 2:
        raise ValueError("never more than two panels in a row")
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)
