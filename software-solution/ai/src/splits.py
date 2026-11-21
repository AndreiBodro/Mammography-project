"""Patient-grouped cross-validation, with the leak checks made executable.

This module exists because of a defect found in the stage-2 DMID pipeline and confirmed by the lab
reviewer: the split stratified by class but keyed on the image, so images of the same patient were
spread across train, validation and test. Measured on the committed DMID split, 13 of the 26 test
images shared an inferred patient with the training set, which makes the reported accuracy
optimistic by an unknown margin.

Both Romanian collections make the fix straightforward -- unlike DMID they publish an explicit
patient identifier -- but two properties of the data decide *how*:

**StratifiedGroupKFold, not GroupShuffleSplit.** Many patients are class-mixed: in RDBMC 51 are
healthy+malignant and 56 benign+malignant, and across the cohort some patients have one
adenopathy-positive and one adenopathy-negative breast. A group therefore has no single label to
stratify on, which is exactly the case ``StratifiedGroupKFold`` is built for.

**Group on the namespaced patient id.** Both collections number patients from ``0001`` and 203 of
the 4-digit ids appear in both, so grouping on the bare prefix would merge 203 pairs of different
people -- a leak hiding one level below the one being fixed. :func:`check_split` asserts the key is
namespaced rather than trusting callers.

At this cohort size a single holdout is not informative: a 20% test split is roughly 30 breasts, so
one borderline case moves accuracy by three points. :func:`repeated_folds` is the intended entry
point, and results belong in the report as mean +/- standard deviation over repeats, never as a
single number.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42

#: Five folds puts ~20% of a ~150-breast cohort in each test split, which is about 30 breasts --
#: the smallest split that still contains a useful number of positives at ~45% prevalence.
DEFAULT_SPLITS = 5

#: Repeats of the whole k-fold procedure under different shuffles, to quantify split variance.
DEFAULT_REPEATS = 5


@dataclass(frozen=True)
class Fold:
    """One train/test partition, by index into the cohort's record list."""

    repeat: int
    fold: int
    train: tuple[int, ...]
    test: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.train) + len(self.test)


class SplitLeakError(AssertionError):
    """Raised when a partition shares a patient between train and test."""


def check_split(groups: list[str], train: tuple[int, ...], test: tuple[int, ...]) -> None:
    """Assert that no patient appears on both sides of one partition.

    This is the executable form of the verification step the stage-3 plan called for. It is cheap,
    so it runs on every fold rather than being a test that might be skipped: a leaking split
    produces a plausible-looking number, which is the most dangerous kind of bug here.
    """
    if not all("-" in group for group in groups):
        offenders = sorted({g for g in groups if "-" not in g})[:5]
        raise SplitLeakError(
            f"grouping key is not collection-namespaced: {offenders}. Both collections number "
            "patients from 0001 and 203 ids collide, so the bare prefix merges different people."
        )

    shared = {groups[i] for i in train} & {groups[i] for i in test}
    if shared:
        raise SplitLeakError(
            f"{len(shared)} patient(s) appear in both train and test: {sorted(shared)[:5]}"
        )


def folds(
    targets: list[int],
    groups: list[str],
    n_splits: int = DEFAULT_SPLITS,
    seed: int = SEED,
    repeat: int = 0,
) -> list[Fold]:
    """One pass of patient-grouped, label-stratified k-fold.

    ``StratifiedGroupKFold`` balances the label across folds while keeping every patient wholly
    inside one fold. It cannot always do both perfectly -- with class-mixed patients the two aims
    genuinely conflict -- so the realised per-fold prevalence is reported by
    :func:`describe` instead of being assumed.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = []
    y = np.asarray(targets)
    for index, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y, groups=groups)):
        train_t, test_t = tuple(int(i) for i in train), tuple(int(i) for i in test)
        check_split(groups, train_t, test_t)
        out.append(Fold(repeat=repeat, fold=index, train=train_t, test=test_t))
    return out


def repeated_folds(
    targets: list[int],
    groups: list[str],
    n_splits: int = DEFAULT_SPLITS,
    repeats: int = DEFAULT_REPEATS,
    seed: int = SEED,
) -> list[Fold]:
    """``repeats`` independent runs of grouped k-fold, each with a different shuffle.

    Repeated grouped cross-validation is the only defensible evaluation at this cohort size. Each
    repeat reshuffles the patient-to-fold assignment, so the spread across repeats measures how much
    of a result is the model and how much is which patients happened to land in the test split.
    """
    out = []
    for repeat in range(repeats):
        out += folds(targets, groups, n_splits=n_splits, seed=seed + repeat, repeat=repeat)
    return out


def describe(fold_list: list[Fold], targets: list[int], groups: list[str]) -> str:
    """A human-readable account of what the folds actually contain.

    Reports realised test-split sizes and prevalences, because ``StratifiedGroupKFold`` cannot
    guarantee either when patients are class-mixed, and a fold that happens to hold two positives
    will produce a wild AUC that needs explaining rather than reporting.
    """
    sizes = [len(f.test) for f in fold_list]
    prevalences = [
        sum(targets[i] for i in f.test) / len(f.test) if f.test else 0.0 for f in fold_list
    ]
    positives = [sum(targets[i] for i in f.test) for f in fold_list]
    repeats = len({f.repeat for f in fold_list})
    return "\n".join(
        [
            f"{len(fold_list)} folds ({repeats} repeat(s) x {len(fold_list) // max(repeats, 1)})",
            f"  test size      min {min(sizes)}  max {max(sizes)}  mean {np.mean(sizes):.1f}",
            (
                f"  test positives min {min(positives)}  max {max(positives)}  "
                f"mean {np.mean(positives):.1f}"
            ),
            f"  test prevalence {np.mean(prevalences):.1%} +/- {np.std(prevalences):.1%}",
            (
                f"  distinct patients {len(set(groups))} over {len(groups)} breasts "
                f"({dict(Counter(Counter(groups).values()))} breasts-per-patient)"
            ),
        ]
    )
