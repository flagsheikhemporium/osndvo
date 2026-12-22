> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# cv-visualizer

**Cross-validation leakage, as a picture.**

![KFold vs PurgedKFold](docs/kfold-vs-purged.png)

Both panels split the same twenty samples into the same four test blocks. The only difference is what each splitter is allowed to train on.

In the top panel, `KFold` trains on every row it isn't testing — including the rows sitting immediately on either side of the test block. When those rows carry labels that resolve a few steps later (*"did the price move 5% over the next 5 days?"*), their label windows reach **into** the test window. The model sees the answer before it's asked the question, and the backtest looks brilliant.

The bottom panel shows the same split with those rows withheld. Red rows are **purged** — their label window overlaps the test block. Notice they show up on *both* sides of it: rows before, whose labels close inside the block, and rows after, which the block's own slowest label reaches forward into. Purple rows are **embargoed** — an extra margin to cut leakage through serial correlation, which purging on its own doesn't catch.

Look at where the purple begins: after the red, not at the edge of the test block. An embargo anchored on the last test row would land inside the region purging already removed, withholding nothing at all.

That gap is the whole point. It's usually explained in prose and asserted in tests. This renders it.

## Install

```bash
pip install -e .
```

`matplotlib` and `numpy` are the only runtime dependencies.

## Use

```python
from cv_visualizer import plot_cv_folds
from sklearn.model_selection import TimeSeriesSplit

ax = plot_cv_folds(TimeSeriesSplit(n_splits=5), X)
ax.figure.savefig("folds.png", dpi=150, bbox_inches="tight")
```

That's the entire API. It returns a matplotlib `Axes`, so it drops into a notebook, a subplot grid, or a README build script.

```python
plot_cv_folds(splitter, X, y=None, groups=None, times=None, ax=None,
              title=None, legend=True)
```

`times` labels the x-axis with real timestamps. It is *purely* an axis concern: a splitter that needs label end times takes them in its own constructor, keeping it drop-in for `cross_val_score`.

## It works with any sklearn-compatible splitter

`KFold` and `TimeSeriesSplit` render as train/test only. **That is the correct output, not a missing feature** — those splitters have no concept of purging, and drawing an empty "purged" key would imply otherwise. The legend only ever keys categories that actually appear.

`TimeSeriesSplit` also shows a *not used in this fold* band: rows the expanding window hasn't reached yet. Those aren't purged rows, and colouring them as though they were would teach the wrong lesson.

### Showing purge and embargo

From outside a splitter, purged and embargoed rows are indistinguishable — sklearn's `split()` yields `(train_idx, test_idx)` and nothing else, so both simply go missing from `train_idx`. Rather than re-deriving that boundary arithmetic here (a second copy would drift, and a drifted copy mislabels bands silently), the splitter is asked to say:

```python
def split_detail(self, X, y=None, groups=None) -> Iterator[FoldDetail]:
    """Same folds as split(), with the dropped rows attributed."""
    # FoldDetail: train, test, purged, embargoed — disjoint index arrays
```

Expose that and the purge/embargo bands light up automatically. Don't, and the diagram falls back to train/test and says so — it never guesses a reason the splitter didn't give.
`purged-cv`'s `PurgedKFold` implements this, and the lead image above is drawn
straight from its output. Two of its boundary conventions are worth knowing
when reading the bands: label windows are **closed**, so a training label that
ends exactly when the test span opens counts as overlapping and is purged; and
the test span's upper edge is the **latest label close** in the fold, not the
last test row — it reaches as far forward as the slowest label in the block.

## Correctness

A diagram that mislabels which rows were purged is worse than no diagram, so
the tests don't check intermediate data structures — they **read the polygons
back off the Axes** and reconstruct which sample index got which colour:

```python
for collection in ax.collections:
    category = by_colour[tuple(collection.get_facecolor()[0])]
    ...  # rebuild {fold: {category: {sample indices}}} from the vertices
```

Those reconstructed sets are then asserted against the splitter's real `split()`
output — including `purged-cv`'s `PurgedKFold`, where the two withheld bands
must exactly account for every row `split()` dropped — and against a
hand-computed table small enough to verify by hand
([`tests/toy.py`](tests/toy.py)). "The model was right but the drawing was
wrong" is a detectable failure here, not an invisible one.

Also enforced:

- every row is coloured exactly once in every fold — no gaps, no double-paint
- a splitter reporting overlapping categories is **rejected**, because a row in
  two categories has no honest colour
- purged and embargoed differ by hatch pattern as well as colour, so they stay
  distinguishable in greyscale and for a red/orange-confusable reader

```bash
python -m pytest
```

The cross-check against the real `PurgedKFold` skips automatically when
`purged-cv` isn't installed, so the suite passes standalone.

## Regenerating the lead image

```bash
pip install -e ../purged-cv   # only needed to redraw, not to use this package
python examples/make_readme_image.py
```

## Related

- **purged-cv** — the `PurgedKFold` splitter this visualises
- [timeleak](https://github.com/martex-dev/timeleak) — static linter that
  finds time-series leakage patterns in source code

## License

MIT


---

### 📡 Signals & updates

- **free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
- Daily picks, fresh setups. [Open →](https://194-242-56-10.sslip.io/m/gh)
