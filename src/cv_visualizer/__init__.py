# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Make cross-validation leakage visible instead of theoretical."""

from cv_visualizer.plot import (
    CATEGORIES,
    COLORS,
    fold_masks,
    legend_handles,
    plot_cv_folds,
    present_categories,
    supports_detail,
)

__version__ = "0.1.0"
__all__ = [
    "plot_cv_folds",
    "fold_masks",
    "legend_handles",
    "present_categories",
    "supports_detail",
    "CATEGORIES",
    "COLORS",
]
