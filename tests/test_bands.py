# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Prove the drawn bands match what the splitter actually did.

The tests that matter here do not inspect intermediate data structures. They
read the polygons back off the Axes — the pixels the reader will actually
see — and reconstruct which sample index got which colour. A diagram that
mislabels a purged row as trained-on teaches the exact mistake the tool exists
to prevent, so "the model was right but the drawing was wrong" has to be a
detectable failure, not an invisible one.
"""

from __future__ import annotations

from typing import Any, Dict, List, Set

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from sklearn.model_selection import KFold, TimeSeriesSplit

from cv_visualizer import (
    CATEGORIES,
    COLORS,
    fold_masks,
    legend_handles,
    plot_cv_folds,
    present_categories,
    supports_detail,
)
from cv_visualizer.plot import _runs
from toy import N_SAMPLES, ToyPurgedSplitter, _TABLE

X = np.zeros((N_SAMPLES, 1))


# ---------------------------------------------------------------------------
# Reading the picture back off the canvas
# ---------------------------------------------------------------------------


def rendered_bands(ax: Any, n_folds: int) -> List[Dict[str, Set[int]]]:
    """Reconstruct ``fold -> category -> {sample indices}`` from the artists.

    Each ``broken_barh`` call leaves one PolyCollection whose colour identifies
    the category and whose vertices give the x-span (sample indices) and the
    y-offset (which fold row).
    """
    by_colour = {to_rgba(hex_): name for name, hex_ in COLORS.items()}
    out: List[Dict[str, Set[int]]] = [
        {c: set() for c in CATEGORIES} for _ in range(n_folds)
    ]

    for collection in ax.collections:
        colour = tuple(collection.get_facecolor()[0])
        category = by_colour[colour]
        for path in collection.get_paths():
            verts = path.vertices
            x0, x1 = float(verts[:, 0].min()), float(verts[:, 0].max())
            y0 = float(verts[:, 1].min())
            fold = int(round(y0 - 0.12))
            out[fold][category].update(range(int(round(x0)), int(round(x1))))
    return out


# ---------------------------------------------------------------------------
# The central cross-check
# ---------------------------------------------------------------------------


def test_drawn_bands_match_hand_computed_ground_truth() -> None:
    """Every band matches the by-hand table in toy.py, read off the canvas."""
    fig, ax = plt.subplots()
    plot_cv_folds(ToyPurgedSplitter(), X, ax=ax)
    drawn = rendered_bands(ax, len(_TABLE))

    for fold, row in enumerate(_TABLE):
        assert drawn[fold]["test"] == set(row["test"]), f"fold {fold} test"
        assert drawn[fold]["purged"] == set(row["purged"]), f"fold {fold} purged"
        assert drawn[fold]["embargoed"] == set(row["embargoed"]), f"fold {fold} embargo"
    plt.close(fig)


def test_drawn_bands_match_splitter_split_output() -> None:
    """The picture agrees with the arrays a user would actually train on.

    This is the check that generalises to any splitter: whatever is drawn blue
    must be exactly ``split()``'s train array, and whatever is drawn orange
    exactly its test array.
    """
    splitter = ToyPurgedSplitter()
    fig, ax = plt.subplots()
    plot_cv_folds(splitter, X, ax=ax)
    drawn = rendered_bands(ax, splitter.get_n_splits())

    for fold, (train, test) in enumerate(splitter.split(X)):
        assert drawn[fold]["train"] == set(train.tolist()), f"fold {fold} train"
        assert drawn[fold]["test"] == set(test.tolist()), f"fold {fold} test"
    plt.close(fig)


@pytest.mark.parametrize(
    "splitter", [KFold(n_splits=4), TimeSeriesSplit(n_splits=4), ToyPurgedSplitter()]
)
def test_every_sample_drawn_exactly_once_per_fold(splitter: Any) -> None:
    """No row is left uncoloured and no row is coloured twice."""
    fig, ax = plt.subplots()
    plot_cv_folds(splitter, X, ax=ax)
    n_folds = len(fold_masks(splitter, X))
    for fold in rendered_bands(ax, n_folds):
        counts = [len(fold[c]) for c in CATEGORIES]
        union: Set[int] = set().union(*(fold[c] for c in CATEGORIES))
        assert sum(counts) == N_SAMPLES, "a row was coloured twice or not at all"
        assert union == set(range(N_SAMPLES))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plain sklearn splitters: two bands is the correct answer, not a gap
# ---------------------------------------------------------------------------


def test_kfold_shows_no_purge_or_embargo() -> None:
    """KFold has no such concept, so those bands must be absent, not empty."""
    assert not supports_detail(KFold(n_splits=4))
    shown = present_categories(KFold(n_splits=4), X)
    assert shown == ["train", "test"]


def test_kfold_train_is_the_exact_complement_of_test() -> None:
    for masks in fold_masks(KFold(n_splits=4), X):
        assert not masks["unused"].any()
        assert np.array_equal(masks["train"], ~masks["test"])


def test_timeseriessplit_tail_is_unused_not_purged() -> None:
    """The rows TimeSeriesSplit hasn't reached are not purged rows.

    Colouring them as purged would teach the wrong lesson, so this asserts the
    distinction explicitly rather than trusting it.
    """
    folds = fold_masks(TimeSeriesSplit(n_splits=4), X)
    assert folds[0]["unused"].any(), "early folds should leave a tail unused"
    for masks in folds:
        assert not masks["purged"].any()
        assert not masks["embargoed"].any()

    # The unused tail sits strictly after the test block, never inside it.
    for masks in folds:
        if masks["unused"].any():
            assert np.flatnonzero(masks["unused"]).min() > np.flatnonzero(
                masks["test"]
            ).max()


def test_timeseriessplit_matches_sklearn_indices() -> None:
    splitter = TimeSeriesSplit(n_splits=4)
    for masks, (train, test) in zip(fold_masks(splitter, X), splitter.split(X)):
        assert set(np.flatnonzero(masks["train"])) == set(train.tolist())
        assert set(np.flatnonzero(masks["test"])) == set(test.tolist())


# ---------------------------------------------------------------------------
# Refusing to draw something misleading
# ---------------------------------------------------------------------------


class OverlappingSplitter:
    """A splitter that claims a row is both tested and purged."""

    def split_detail(self, X: Any, y: Any = None, groups: Any = None):
        yield {
            "train": np.array([5, 6, 7]),
            "test": np.array([0, 1, 2]),
            "purged": np.array([2, 3]),  # 2 is also in test
            "embargoed": np.array([4]),
        }


def test_overlapping_categories_are_rejected() -> None:
    """A row that belongs to two categories has no honest colour."""
    with pytest.raises(ValueError, match="disjoint"):
        fold_masks(OverlappingSplitter(), np.zeros((8, 1)))


def test_mismatched_times_length_is_rejected() -> None:
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="align"):
        plot_cv_folds(KFold(n_splits=3), X, times=np.arange(5), ax=ax)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------


def test_legend_keys_every_category_that_is_drawn() -> None:
    """CLAUDE.md: never make the reader infer meaning from colour alone."""
    fig, ax = plt.subplots()
    plot_cv_folds(ToyPurgedSplitter(), X, ax=ax)
    keyed = {t.get_text() for t in ax.get_legend().get_texts()}
    assert len(keyed) == len(present_categories(ToyPurgedSplitter(), X))
    assert any("purged" in k for k in keyed)
    assert any("embargoed" in k for k in keyed)
    plt.close(fig)


def test_legend_does_not_key_absent_categories() -> None:
    fig, ax = plt.subplots()
    plot_cv_folds(KFold(n_splits=4), X, ax=ax)
    keyed = {t.get_text() for t in ax.get_legend().get_texts()}
    assert not any("purged" in k for k in keyed)
    assert not any("used in this fold" in k for k in keyed)
    plt.close(fig)


def test_purged_and_embargoed_are_distinguishable_without_colour() -> None:
    """Redundant encoding: the two withheld bands differ by hatch too."""
    handles = {h.get_label(): h for h in legend_handles(CATEGORIES)}
    purged = next(h for k, h in handles.items() if k.startswith("purged"))
    embargoed = next(h for k, h in handles.items() if k.startswith("embargoed"))
    assert purged.get_hatch() and embargoed.get_hatch()
    assert purged.get_hatch() != embargoed.get_hatch()


# ---------------------------------------------------------------------------
# The run-length helper, which decides where a band starts and stops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mask, expected",
    [
        ([0, 0, 0], []),
        ([1, 1, 1], [(0, 3)]),
        ([1, 0, 1], [(0, 1), (2, 1)]),
        ([0, 1, 1, 0, 1], [(1, 2), (4, 1)]),
        ([1], [(0, 1)]),
    ],
)
def test_runs(mask: List[int], expected: List[Any]) -> None:
    assert _runs(np.array(mask, dtype=bool)) == expected


def test_runs_keeps_a_hole_a_hole() -> None:
    """KFold's training set has a gap; it must not be smeared shut."""
    masks = fold_masks(KFold(n_splits=4), X)[1]
    assert len(_runs(masks["train"])) == 2


# ---------------------------------------------------------------------------
# Activates automatically once purged-cv ships split_detail()
# ---------------------------------------------------------------------------


def test_against_real_purged_cv_when_available() -> None:
    """Cross-check against the real splitter, per CLAUDE.md.

    Skips until purged-cv exports a PurgedKFold implementing ``split_detail()``
    -- see purged-cv/API_NOTES.md. Deliberately signature-agnostic: it gates on
    the capability first and passes only the one argument purged-cv documents as
    required, so this keeps skipping cleanly rather than erroring while that
    package's constructor is still settling.
    """
    purged_cv = pytest.importorskip("purged_cv")
    PurgedKFold = getattr(purged_cv, "PurgedKFold", None)
    if PurgedKFold is None:
        pytest.skip("purged_cv does not export PurgedKFold yet")
    if not hasattr(PurgedKFold, "split_detail"):
        pytest.skip("PurgedKFold does not implement split_detail() yet")

    n = 100
    data = np.zeros((n, 1))
    splitter = PurgedKFold(5, label_end_times=np.arange(n) + 5)
    if not supports_detail(splitter):
        pytest.skip("split_detail() is not callable on this instance")

    fig, ax = plt.subplots()
    plot_cv_folds(splitter, data, ax=ax)
    drawn = rendered_bands(ax, splitter.get_n_splits())

    for fold, (train, test) in enumerate(splitter.split(data)):
        assert drawn[fold]["train"] == set(train.tolist()), f"fold {fold} train"
        assert drawn[fold]["test"] == set(test.tolist()), f"fold {fold} test"
        # Whatever split() withheld must be fully accounted for by the two
        # withheld bands -- no row may be silently reclassified as unused.
        withheld = set(range(n)) - set(train.tolist()) - set(test.tolist())
        assert drawn[fold]["purged"] | drawn[fold]["embargoed"] == withheld
        assert not drawn[fold]["unused"], "a purged row must not render as unused"
    plt.close(fig)


class OpaqueSplitter:
    """Drops rows from training without saying why -- only split(), no detail.

    Stands in for any purging splitter that hasn't implemented split_detail():
    the visualiser can see that rows went missing, but not the reason.
    """

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return 2

    def split(self, X: Any, y: Any = None, groups: Any = None):
        yield np.arange(8, 20), np.arange(0, 5)  # rows 5-7 withheld, unexplained
        yield np.arange(0, 12), np.arange(15, 20)  # rows 12-14 withheld


def test_unexplained_drops_do_not_claim_a_reason() -> None:
    """A dropped row must not be labelled "not reached" when it may be purged.

    The two cases are indistinguishable from outside a splitter, so the wording
    has to follow what is actually known. Claiming a row was merely not-reached
    when it was deliberately purged teaches the wrong lesson as surely as
    colouring it wrong would.
    """
    splitter = OpaqueSplitter()
    assert not supports_detail(splitter)

    masks = fold_masks(splitter, X)[0]
    assert set(np.flatnonzero(masks["unused"])) == {5, 6, 7}

    keyed = {h.get_label() for h in legend_handles(["unused"], detailed=False)}
    assert keyed == {"withheld (splitter gave no reason)"}


def test_reported_leftovers_may_claim_not_reached() -> None:
    """When the splitter DOES attribute its drops, leftovers really are unreached."""
    keyed = {h.get_label() for h in legend_handles(["unused"], detailed=True)}
    assert keyed == {"unused (not reached this fold)"}
