import importlib.util
import inspect
import math
from pathlib import Path
import subprocess
import sys

if importlib.util.find_spec("engbayesopt") is None or not hasattr(__import__("engbayesopt"), "plotting"):
    root_candidates = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]
    installed_local = False
    for candidate in root_candidates:
        if (candidate / "src" / "engbayesopt").is_dir():
            sys.path.insert(0, str(candidate / "src"))
            installed_local = True
            break
    if not installed_local:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "git+https://github.com/ktwyw/engbayesopt.git",
            ]
        )

from IPython.display import Code, Image, display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import engbayesopt
from engbayesopt.plotting import (
    COLORS,
    JOSEY_CMAP,
    LINE_CYCLE,
    figure,
    palette,
    panel_label,
    slope_triangle,
    use_style,
)

use_style()

R = np.random.default_rng

ROOT = Path.cwd()
for _candidate in (ROOT, ROOT.parent, ROOT.parent.parent):
    if (_candidate / "pyproject.toml").is_file():
        ROOT = _candidate
        break
FIGURES = ROOT / "_build" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def show_source(obj):
    """Display the source code of an engbayesopt function or class."""
    return Code(inspect.getsource(obj), language="python")


def table(rows, columns, fmt: str = "%.4g") -> None:
    """Print a list of rows as a compact aligned table."""
    df = pd.DataFrame(rows, columns=columns)
    print(df.to_string(index=False, float_format=lambda v: fmt % v))


def show_figure(fig, stem: str) -> None:
    """Save publication raster/vector figures and embed the exact 200-dpi PNG in the cell output."""
    png_path = FIGURES / f"{stem}.png"
    fig.savefig(png_path, dpi=200)
    fig.savefig(FIGURES / f"{stem}.svg")
    display(Image(filename=str(png_path)))
    plt.close(fig)


print(f"engbayesopt {engbayesopt.__version__} ready (math.pi={math.pi:.4f})")
