# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Render cross-validation fold boundaries as horizontal bands over a timeline.

The diagram's job is to make leakage visible. That makes accuracy the whole
point: a band that mislabels which rows were purged actively teaches the wrong
thing, which is worse than no diagram. Every rendering decision here is driven
by that, and the module refuses to guess when it does not know.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

__all__ = [
    "CATEGORIES",
    "COLORS",
    "fold_masks",
    "legend_handles",
    "plot_cv_folds",
    "present_categories",
    "supports_detail",
]

# Order matters: it is legend order, and it is the order a reader should think
# about the categories in — what you train on, what you score on, then the two
# reasons a row was withheld.
CATEGORIES: Tuple[str, ...] = ("train", "test", "purged", "embargoed", "unused")

COLORS: Dict[str, str] = {
    "train": "#4878A6",
    "test": "#E1812C",
    "purged": "#C03D3E",
    "embargoed": "#8C69B8",
    "unused": "#E9E9E9",
}

# Hatching is redundant encoding, not decoration. The two withheld categories
# carry the diagram's actual lesson, and they must stay distinguishable in
# greyscale print and for a red/orange-confusable reader.
HATCHES: Dict[str, str] = {
    "train": "",
    "test": "",
    "purged": "///",
    "embargoed": "\\\\\\",
    "unused": "",
}

LABELS: Dict[str, str] = {
    "train": "train",
    "test": "test",
    "purged": "purged (label window overlaps test)",
    "embargoed": "embargoed (serial-correlation margin)",
    "unused": "not used in this fold",
}

# When a splitter reports its reasons, anything left over really is a row the
# fold never reached — TimeSeriesSplit's tail. When it does not, the leftovers
# are rows dropped for an unstated reason, and calling those "not reached"
# would be a confident false claim about a splitter that may well have purged
# them. The wording follows what we actually know.
UNUSED_LABEL_DETAILED = "unused (not reached this fold)"
UNUSED_LABEL_OPAQUE = "withheld (splitter gave no reason)"


def _n_samples(X: Any) -> int:
    """Number of rows in ``X``, accepting an array, a DataFrame, or an int."""
    if isinstance(X, (int, np.integer)):
        return int(X)
    shape = getattr(X, "shape", None)
    if shape is not None:
        return int(shape[0])
    return len(X)


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Contiguous ``(start, width)`` runs of True in a boolean mask.

    Widths are in row units, so row ``i`` spans ``[i, i + 1)`` and adjacent
    rows produce touching bands. Emitting real runs rather than one bar per row
    is what keeps the picture honest about non-contiguous sets: plain ``KFold``
    leaves a hole in its training set, and that hole must render as a hole.
    """
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    deltas = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(deltas == 1)
    ends = np.flatnonzero(deltas == -1)
    return [(int(s), int(e - s)) for s, e in zip(starts, ends)]


def _field(fold: Any, name: str) -> Optional[np.ndarray]:
    """Read ``name`` off a FoldDetail-like object, by attribute or by key."""
    value = getattr(fold, name, None)
    if value is None and isinstance(fold, dict):
        value = fold.get(name)
    return None if value is None else np.asarray(value, dtype=int)


def _mask_from(indices: Optional[np.ndarray], n: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    if indices is not None and len(indices):
        mask[indices] = True
    return mask


def supports_detail(splitter: Any) -> bool:
    """Whether ``splitter`` can attribute its dropped rows to purge vs embargo.

    Plain sklearn splitters cannot, and that is correct for them rather than a
    missing feature — ``KFold`` has no concept of purging. Splitters that do
    should expose ``split_detail()``; see ``purged-cv/API_NOTES.md`` for the
    contract.
    """
    return callable(getattr(splitter, "split_detail", None))


def fold_masks(
    splitter: Any,
    X: Any,
    y: Any = None,
    groups: Any = None,
) -> List[Dict[str, np.ndarray]]:
    """Per fold, one boolean mask per category. This is the whole data model.

    Every row lands in exactly one category. ``unused`` is computed here as the
    remainder rather than taken from the splitter, because a row that is merely
    not-yet-reached — ``TimeSeriesSplit`` leaves a tail of them — is not a
    purged row and must never be drawn as one.

    Raises:
        ValueError: If a splitter reports overlapping categories, which would
            make a row's colour ambiguous.
    """
    n = _n_samples(X)
    detailed = supports_detail(splitter)
    iterator = (
        splitter.split_detail(X, y, groups) if detailed else splitter.split(X, y, groups)
    )

    folds: List[Dict[str, np.ndarray]] = []
    for fold in iterator:
        if detailed:
            parts = {name: _field(fold, name) for name in CATEGORIES[:4]}
        else:
            train, test = (np.asarray(a, dtype=int) for a in fold)
            parts = {"train": train, "test": test, "purged": None, "embargoed": None}

        masks = {name: _mask_from(idx, n) for name, idx in parts.items()}

        claimed = np.zeros(n, dtype=bool)
        for mask in masks.values():
            claimed |= mask
        if sum(int(m.sum()) for m in masks.values()) != int(claimed.sum()):
            raise ValueError(
                f"{type(splitter).__name__} reported overlapping categories in a "
                "fold. train/test/purged/embargoed must be pairwise disjoint, or "
                "a row cannot be given one unambiguous colour."
            )

        masks["unused"] = ~claimed
        folds.append(masks)

    if not folds:
        raise ValueError(f"{type(splitter).__name__} produced no folds.")
    return folds


def present_categories(
    splitter: Any,
    X: Any,
    y: Any = None,
    groups: Any = None,
) -> List[str]:
    """Categories that actually occur in at least one fold, in canonical order.

    Used to build a legend that keys only what is on screen. A legend entry for
    a category that never appears is its own small lie — a reader scanning the
    key for "purged" should not find one above a diagram that has none.
    """
    folds = fold_masks(splitter, X, y, groups)
    return [c for c in CATEGORIES if any(fold[c].any() for fold in folds)]


def legend_handles(
    categories: Sequence[str], detailed: Optional[bool] = None
) -> List[Patch]:
    """Proxy artists, one per category.

    Bands are drawn per fold, so letting matplotlib collect labels itself would
    yield one legend entry per band. These give exactly one key per category,
    in ``CATEGORIES`` order.

    Args:
        categories: Which categories to key.
        detailed: Whether the source splitter attributed its dropped rows. This
            only changes the wording of the leftover category, which must not
            claim a reason the splitter never gave.
    """

    def label(category: str) -> str:
        if category == "unused" and detailed is not None:
            return UNUSED_LABEL_DETAILED if detailed else UNUSED_LABEL_OPAQUE
        return LABELS[category]

    return [
        Patch(
            facecolor=COLORS[c],
            hatch=HATCHES[c],
            edgecolor="white" if HATCHES[c] else "none",
            linewidth=0,
            label=label(c),
        )
        for c in CATEGORIES
        if c in categories
    ]


def plot_cv_folds(
    splitter: Any,
    X: Any,
    y: Any = None,
    groups: Any = None,
    times: Optional[Sequence[Any]] = None,
    ax: Optional[Axes] = None,
    title: Optional[str] = None,
    legend: bool = True,
) -> Axes:
    """Draw each CV fold as a horizontal band of train/test/purge/embargo.

    Args:
        splitter: Any sklearn-compatible splitter. If it exposes
            ``split_detail()`` the purged and embargoed regions are drawn as
            distinct bands; otherwise only train/test/unused are shown, which
            is the accurate rendering for a splitter without those concepts.
        X: The dataset, or just its row count.
        y, groups: Passed through to the splitter.
        times: Observation time per row, used to label the x-axis. Purely an
            axis concern — a splitter that needs label end times takes them in
            its own constructor, so that it stays drop-in for
            ``cross_val_score``.
        ax: Axes to draw on. Created if omitted.
        title: Axes title.
        legend: Whether to attach a per-axes legend. Pass ``False`` when
            several panels share one figure-level legend.

    Returns:
        The Axes, so this composes into notebooks and larger figures.
    """
    folds = fold_masks(splitter, X, y, groups)
    n = _n_samples(X)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 0.42 * len(folds) + 1.8))

    present: List[str] = []
    for row, masks in enumerate(folds):
        for category in CATEGORIES:
            runs = _runs(masks[category])
            if not runs:
                continue
            if category not in present:
                present.append(category)
            ax.broken_barh(
                runs,
                (row + 0.12, 0.76),
                facecolors=COLORS[category],
                hatch=HATCHES[category],
                edgecolor="white" if HATCHES[category] else "none",
                linewidth=0.0,
            )

    ax.set_ylim(len(folds), 0)  # fold 0 at the top, reading downward like text
    ax.set_yticks([i + 0.5 for i in range(len(folds))])
    ax.set_yticklabels([f"fold {i}" for i in range(len(folds))])
    ax.set_xlim(0, n)

    if times is not None:
        _apply_time_axis(ax, times, n)
    else:
        # Sample indices are integers; a tick at 2.5 names no row.
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("sample index (time order →)")

    ax.tick_params(axis="both", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#BBBBBB")

    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)

    if legend:
        ordered = [c for c in CATEGORIES if c in present]
        ax.legend(
            handles=legend_handles(ordered, detailed=supports_detail(splitter)),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncols=min(len(ordered), 3),
            frameon=False,
            fontsize=9,
        )
    return ax


def _apply_time_axis(ax: Axes, times: Sequence[Any], n: int) -> None:
    """Label the positional x-axis with real timestamps.

    Bands are positioned by row, not by timestamp, so that rows of unequal
    spacing still render as equal-width cells — the diagram is about which
    rows land where, not about elapsed time. The ticks therefore map positions
    back to labels rather than rescaling the axis.
    """
    values = np.asarray(times)
    if len(values) != n:
        raise ValueError(
            f"times has {len(values)} entries but X has {n} rows; they must align."
        )

    n_ticks = min(8, n)
    positions = np.unique(np.linspace(0, n - 1, n_ticks).round().astype(int))
    ax.set_xticks(positions + 0.5)

    if np.issubdtype(values.dtype, np.datetime64):
        labels = [str(np.datetime_as_string(values[p], unit="D")) for p in positions]
        ax.set_xlabel("date →")
    else:
        labels = [str(values[p]) for p in positions]
        ax.set_xlabel("time →")
    ax.set_xticklabels(labels, fontsize=9)
