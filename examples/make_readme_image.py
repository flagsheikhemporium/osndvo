# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Generate the README's lead image: naive KFold vs the real PurgedKFold.

Run from the repository root::

    python examples/make_readme_image.py

Requires purged-cv to be importable (``pip install -e ../purged-cv``). The
rendered PNG is committed, so cloning this repo does not require it — only
regenerating the image does.

The point of the picture is the contrast. Both panels split the *same* twenty
samples into the same four test blocks. Every row's label closes two rows after
the row itself, and the only difference between the panels is whether the
splitter accounts for that.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold

from cv_visualizer import (
    CATEGORIES,
    legend_handles,
    plot_cv_folds,
    present_categories,
)

try:
    from purged_cv import PurgedKFold
except ImportError:  # pragma: no cover - only hit when regenerating the image
    sys.exit(
        "This script needs purged-cv to draw the purged panel:\n"
        "    pip install -e ../purged-cv\n"
        "The committed docs/kfold-vs-purged.png does not require it."
    )

N_SAMPLES = 20
LABEL_HORIZON = 2  # each row's label closes 2 rows later
EMBARGO_PCT = 0.10
OUT = ROOT / "docs" / "kfold-vs-purged.png"


def main() -> None:
    X = np.zeros((N_SAMPLES, 1))
    label_end_times = np.arange(N_SAMPLES) + LABEL_HORIZON

    naive = KFold(n_splits=4)
    purged = PurgedKFold(
        4, label_end_times=label_end_times, embargo_pct=EMBARGO_PCT
    )

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 5.6), layout="constrained", sharex=True
    )

    plot_cv_folds(
        naive,
        X,
        ax=top,
        legend=False,
        title="KFold(4)  —  trains on everything it isn't testing",
    )
    plot_cv_folds(
        purged,
        X,
        ax=bottom,
        legend=False,
        title=(
            f"PurgedKFold(4, embargo_pct={EMBARGO_PCT})  —  withholds rows whose "
            "labels reach into the test window"
        ),
    )

    top.set_xlabel("")

    # Key only what both panels actually show, so the legend can't advertise a
    # band that isn't there. One figure-level legend rather than two per-panel
    # ones: the categories mean the same thing in both, and repeating the key
    # invites the reader to think they don't.
    shown = [
        c
        for c in CATEGORIES
        if c in set(present_categories(naive, X)) | set(present_categories(purged, X))
    ]
    fig.legend(
        handles=legend_handles(shown),
        loc="outside lower center",
        ncols=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Same 20 samples, same 4 test blocks — the difference is what gets trained on",
        fontsize=12.5,
        fontweight="bold",
    )

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
