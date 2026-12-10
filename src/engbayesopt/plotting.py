"""Shared figure style for engbayesopt notebooks and README gallery: clean typography, subtle grids,
and a 14-stop diverging palette and colour map adapted from Josey et al., Nature 636, 635-639 (2024).

Matplotlib is imported lazily so importing ``engbayesopt`` keeps zero non-NumPy dependencies.
"""

from __future__ import annotations

import numpy as np

# 14-stop diverging RGB palette adapted from Josey, S. A. et al., Nature 636, 635-639 (2024),
# https://doi.org/10.1038/s41586-024-08368-y (cool plum -> indigo -> blue -> neutral -> peach -> crimson).
JOSEY_RGB = (
    (128, 46, 128),   # 0  plum
    (89, 51, 115),    # 1  deep violet
    (77, 51, 153),    # 2  indigo
    (77, 102, 179),   # 3  cobalt blue
    (77, 153, 191),   # 4  cerulean
    (153, 204, 230),  # 5  sky blue
    (224, 236, 243),  # 6  pale ice
    (251, 229, 216),  # 7  pale peach
    (251, 204, 180),  # 8  soft apricot
    (245, 170, 137),  # 9  salmon peach
    (228, 128, 102),  # 10 warm coral
    (208, 85, 72),    # 11 vermilion
    (184, 37, 49),    # 12 crimson
    (153, 26, 38),    # 13 deep carmine
)

JOSEY_COLORS = tuple(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in JOSEY_RGB)

COLORS = {
    "plum":      JOSEY_COLORS[0],
    "violet":    JOSEY_COLORS[1],
    "indigo":    JOSEY_COLORS[2],
    "cobalt":    JOSEY_COLORS[3],
    "cerulean":  JOSEY_COLORS[4],
    "sky":       JOSEY_COLORS[5],
    "ice":       JOSEY_COLORS[6],
    "peach":     JOSEY_COLORS[7],
    "apricot":   JOSEY_COLORS[8],
    "salmon":    JOSEY_COLORS[9],
    "coral":     JOSEY_COLORS[10],
    "vermilion": JOSEY_COLORS[11],
    "crimson":   JOSEY_COLORS[12],
    "carmine":   JOSEY_COLORS[13],
}

# High-contrast categorical cycle alternating cool and warm stops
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
    6: (COLORS["plum"], COLORS["indigo"], COLORS["cerulean"], COLORS["salmon"], COLORS["vermilion"], COLORS["carmine"]),
}


def get_cmap():
    """Return and register the 256-level ``josey2024`` Matplotlib colour map."""
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "josey2024",
        [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in JOSEY_RGB],
        N=256,
    )
    if "josey2024" not in mpl.colormaps:
        mpl.colormaps.register(cmap, name="josey2024")
    return cmap


def palette(n: int) -> list[str]:
    """Return ``n`` high-contrast hex colours ordered cool-to-warm along the Josey 2024 scale."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    n = int(n)
    if n in _ORDERED:
        return list(_ORDERED[n])
    cmap = get_cmap()
    import matplotlib as mpl

    n_cool = n // 2
    n_warm = n - n_cool
    ts = np.concatenate([np.linspace(0.0, 0.35, n_cool), np.linspace(0.74, 1.0, n_warm)])
    return [mpl.colors.to_hex(cmap(float(t))) for t in ts]


def use_style(dpi: int = 110) -> None:
    """Apply the Josey 2024 publication style globally in Matplotlib."""
    import matplotlib as mpl
    from cycler import cycler

    get_cmap()
    mpl.rcParams.update(
        {
            "figure.figsize": (7.0, 4.0),
            "figure.dpi": dpi,
            "savefig.dpi": 180,
            "axes.prop_cycle": cycler(color=LINE_CYCLE),
            "image.cmap": "josey2024",
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.8,
            "lines.markersize": 5,
            "mathtext.fontset": "dejavusans",
        }
    )
