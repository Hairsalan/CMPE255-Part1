"""Small helper functions shared by the notebooks.

They are kept deliberately short so each one can be explained in one sentence
during the presentation.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import FIGURES_DIR, TABLES_DIR

# ---------------------------------------------------------------------------
# Colour palette (colour-blind-checked categorical order; never cycle colours)
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"     # figure background
INK = "#0b0b0b"         # titles / primary text
INK2 = "#52514e"        # axis labels, secondary text
GRID = "#e4e3df"        # recessive grid lines
NEUTRAL = "#f0efec"     # neutral midpoint for diverging maps

# Categorical colours, always used in this order (slot 1 = first category, ...)
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
       "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Sequential (magnitude): one hue, light -> dark
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])

# Diverging (sign, e.g. correlation): blue <- neutral grey -> red
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#86b6ef", NEUTRAL, "#f0a3a2", "#c23a39"])


def set_plot_style():
    """Use one consistent, readable style for every figure in the project."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.figsize": (10, 5),
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=CAT),
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
    })


def save_fig(fig, dataset, name):
    """Save a matplotlib figure to reports/figures/<dataset>/<name>.png."""
    out_dir = FIGURES_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    return path


def save_table(df, dataset, name, index=True):
    """Save a DataFrame to reports/tables/<dataset>/<name>.csv."""
    out_dir = TABLES_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def missing_report(df):
    """Count and percentage of missing values per column, largest first."""
    counts = df.isna().sum()
    report = pd.DataFrame({
        "missing_count": counts,
        "missing_pct": (counts / len(df) * 100).round(2),
        "dtype": df.dtypes.astype(str),
    })
    return report.sort_values("missing_count", ascending=False)


def regression_metrics(y_true, y_pred, include_mape=False):
    """Return MAE, RMSE, R² (and optionally MAPE) as a dict.

    MAPE is optional because it is undefined when y_true contains zeros
    (e.g. Airbnb listings with price 0). It is suitable for energy load.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }
    if include_mape:
        metrics["MAPE_%"] = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return metrics
