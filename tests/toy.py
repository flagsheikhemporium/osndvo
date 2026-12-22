# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""A hand-computed toy splitter, used as ground truth until purged-cv exists.

This is deliberately NOT a reimplementation of purge/embargo arithmetic — the
fold membership below is written out by hand so it cannot drift from a real
implementation. It exists so the four-band rendering path can be exercised and
verified now; once purged-cv ships `split_detail()`, the real splitter replaces
it and these numbers become a regression check.

Toy setup — 20 samples, indices 0..19, in time order:
  * 4 contiguous test folds of 5 rows each
  * each row's label closes 2 rows later, so a row i is PURGED when its label
    window [i, i+2] reaches into the test block
  * embargo of 1 row immediately AFTER each test block

Worked by hand, fold by fold:
  fold 0  test 0-4    purge  none (no training rows precede the block)
                      embargo 5
  fold 1  test 5-9    purge  3,4   (labels close at 5 and 6 -> inside test)
                      embargo 10
  fold 2  test 10-14  purge  8,9   (labels close at 10 and 11 -> inside test)
                      embargo 15
  fold 3  test 15-19  purge  13,14 (labels close at 15 and 16 -> inside test)
                      embargo none (nothing follows the final block)
"""

from __future__ import annotations

from typing import Any, Iterator, List, NamedTuple

import numpy as np

N_SAMPLES = 20


class FoldDetail(NamedTuple):
    """Mirrors the shape proposed in purged-cv/API_NOTES.md."""

    train: np.ndarray
    test: np.ndarray
    purged: np.ndarray
    embargoed: np.ndarray


# Hand-written ground truth. Do not compute these.
_TABLE = [
    {"test": range(0, 5), "purged": [], "embargoed": [5]},
    {"test": range(5, 10), "purged": [3, 4], "embargoed": [10]},
    {"test": range(10, 15), "purged": [8, 9], "embargoed": [15]},
    {"test": range(15, 20), "purged": [13, 14], "embargoed": []},
]


class ToyPurgedSplitter:
    """Replays the hand-computed table above through both API shapes."""

    def __init__(self, n_samples: int = N_SAMPLES) -> None:
        self.n_samples = n_samples

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return len(_TABLE)

    def split_detail(
        self, X: Any = None, y: Any = None, groups: Any = None
    ) -> Iterator[FoldDetail]:
        for row in _TABLE:
            test = np.asarray(list(row["test"]), dtype=int)
            purged = np.asarray(row["purged"], dtype=int)
            embargoed = np.asarray(row["embargoed"], dtype=int)
            dropped = set(test.tolist()) | set(purged.tolist()) | set(embargoed.tolist())
            train = np.asarray(
                [i for i in range(self.n_samples) if i not in dropped], dtype=int
            )
            yield FoldDetail(train, test, purged, embargoed)

    def split(self, X: Any = None, y: Any = None, groups: Any = None):
        """The sklearn-facing view: the detail collapses to (train, test)."""
        for detail in self.split_detail(X, y, groups):
            yield detail.train, detail.test
