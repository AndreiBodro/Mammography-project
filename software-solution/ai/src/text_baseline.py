"""Text-only baselines for axillary adenopathy, under patient-grouped cross-validation.

This is the baseline ``documentation/adenopathy-research.md`` §6.1 argues for: Moroz-Dubenco and
Andreica reported TF-IDF + Random Forest at ~80% accuracy on this very corpus of Romanian
mammography reports, so a transformer is not the place to start and TF-IDF is the number the lab
will compare against.

Four things make this honest rather than merely easy.

**The vectoriser is fitted inside each fold.** Fitting TF-IDF on the whole cohort first leaks test
vocabulary and document frequencies into training. Everything is wrapped in a
:class:`~sklearn.pipeline.Pipeline` so ``fit`` only ever sees the training split.

**Text is restricted to the breast's own side.** Reports are patient-level in both collections, so
raw text hands a model its sibling breast's findings. See :mod:`src.reports`.

**Nodal sentences are scrubbed, and the gap is reported.** The label is read out of those sentences,
so leaving them in measures nothing. The scrubbed-vs-unscrubbed difference is reported as a result
in its own right: it is the evidence that the honest number is honest.

**The redaction marker is not a token.** :func:`src.labels.scrub_nodal` can leave a marker where it
removes a sentence, which is useful for a human reading the text -- but a *count* of removed nodal
sentences is close to a direct statement of the label, so TF-IDF would happily learn it. Features
are therefore built with an empty marker, and :func:`length_confound` measures what remains: the
scrubbed documents of positive cases are still slightly shorter, and that residual is a limitation
to report, not to hide.
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src import labels, splits
from src.cohort import Cohort
from src.reports import normalise
from src.schema import BreastRecord

SEED = 42

#: Romanian stop words that carry no diagnostic content. Deliberately short: a long hand-made list
#: on a 200-document corpus removes signal as readily as noise, and TF-IDF already down-weights
#: ubiquitous terms.
STOP_WORDS = [
    "si", "sau", "de", "la", "in", "cu", "pe", "din", "este", "sunt", "un", "o", "se",
    "care", "ale", "al", "a", "pentru", "prin", "ca", "fost", "dintre", "intre", "nivelul",
]


def build_features(records: list[BreastRecord], include_biopsy: bool, scrub: bool) -> list[str]:
    """The text each record is allowed to contribute, as one document per breast.

    ``include_biopsy`` must be stated explicitly. The biopsy narrative is admissible here because
    malignancy is a cohort condition rather than the target, but it is *not* admissible for
    predicting malignant/benign/healthy, where it is the label itself. See
    :meth:`~src.schema.BreastRecord.features_text`.
    """
    documents = []
    for record in records:
        text = record.features_text(include_biopsy=include_biopsy)
        if scrub:
            # Empty marker: see the module docstring on why a redaction token must not survive.
            text = labels.scrub_nodal(text, marker="")
        documents.append(normalise(text))
    return documents


def length_confound(cohort: Cohort, include_biopsy: bool = True) -> str:
    """How much label information survives in document *length* after scrubbing.

    Scrubbing deletes whole sentences, and cases with nodal disease tend to have more nodal
    sentences to delete, so the surviving documents differ in length by label. TF-IDF's L2
    normalisation absorbs much of this but not all of it. Quantified here so the report can state
    the residual rather than claim the scrub was perfect.
    """
    targets = np.asarray(cohort.targets)
    rows = []
    for scrub in (False, True):
        lengths = np.array([len(d) for d in build_features(cohort.records, include_biopsy, scrub)])
        pos, neg = lengths[targets == 1], lengths[targets == 0]
        # Point-biserial correlation between length and label.
        correlation = float(np.corrcoef(lengths, targets)[0, 1]) if lengths.std() else 0.0
        rows.append(
            f"  {'scrubbed' if scrub else 'raw     '}  "
            f"mean chars pos {pos.mean():7.0f}  neg {neg.mean():7.0f}  "
            f"corr(length, label) {correlation:+.3f}"
        )
    return "document length as a confound:\n" + "\n".join(rows)


def _models(seed: int = SEED) -> dict[str, Pipeline]:
    """The baseline model set.

    Both are regularised hard, because 200 documents against a vocabulary of thousands is a regime
    where an unregularised linear model memorises the training split perfectly.
    """
    vectoriser = {
        "sublinear_tf": True,
        "min_df": 2,
        "max_df": 0.9,
        "ngram_range": (1, 2),
        "stop_words": STOP_WORDS,
        "strip_accents": "unicode",
    }
    return {
        "tfidf+logreg": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectoriser)),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "tfidf+randomforest": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectoriser)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


@dataclass
class Result:
    """Fold-wise metrics for one configuration."""

    model: str
    scrubbed: bool
    include_biopsy: bool
    folds: dict[str, list[float]] = field(default_factory=dict)
    #: ``{repeat: {breast_id: probability}}`` -- each breast predicted exactly once per repeat, by a
    #: model that never saw that breast's patient. Mirrors ``image_baseline.Result.out_of_fold``
    #: field for field, which is what lets :mod:`src.fusion` join the two branches without either
    #: knowing about the other.
    out_of_fold: dict[int, dict[str, float]] = field(default_factory=dict)

    def mean(self, metric: str) -> float:
        return float(np.mean(self.folds[metric]))

    def std(self, metric: str) -> float:
        return float(np.std(self.folds[metric]))

    def line(self, metrics: tuple[str, ...]) -> str:
        label = f"{self.model}{'' if self.scrubbed else ' [UNSCRUBBED]'}"
        cells = "  ".join(
            f"{self.mean(m):.3f}+/-{self.std(m):.3f}" for m in metrics if m in self.folds
        )
        return f"  {label:34} {cells}"


METRICS = ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")


def _score(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    predicted = (y_prob >= 0.5).astype(int)
    single_class = len(set(y_true.tolist())) < 2
    return {
        # A fold that happens to hold one class makes AUC undefined; chance is the honest stand-in.
        "roc_auc": 0.5 if single_class else roc_auc_score(y_true, y_prob),
        "pr_auc": float(y_true.mean()) if single_class else average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
    }


def evaluate(
    cohort: Cohort,
    model_name: str,
    scrub: bool = True,
    include_biopsy: bool = True,
    n_splits: int = splits.DEFAULT_SPLITS,
    repeats: int = splits.DEFAULT_REPEATS,
    seed: int = SEED,
) -> Result:
    """Run one configuration over repeated patient-grouped folds."""
    documents = np.asarray(build_features(cohort.records, include_biopsy, scrub), dtype=object)
    targets = np.asarray(cohort.targets)
    groups = cohort.groups

    pipeline = _models(seed)[model_name]
    result = Result(model=model_name, scrubbed=scrub, include_biopsy=include_biopsy)
    result.folds = {metric: [] for metric in METRICS}
    breast_ids = [record.breast_id for record in cohort.records]

    for fold in splits.repeated_folds(
        targets.tolist(), groups, n_splits=n_splits, repeats=repeats, seed=seed
    ):
        train, test = list(fold.train), list(fold.test)
        # Fitted on the training split only -- vocabulary and document frequencies included.
        pipeline.fit(documents[train].tolist(), targets[train])
        probabilities = pipeline.predict_proba(documents[test].tolist())[:, 1]
        for metric, value in _score(targets[test], probabilities).items():
            result.folds[metric].append(value)
        result.out_of_fold.setdefault(fold.repeat, {}).update(
            {breast_ids[i]: float(p) for i, p in zip(test, probabilities, strict=True)}
        )

    return result


def chance_baselines(cohort: Cohort) -> str:
    """What a model must beat to mean anything.

    At 43% prevalence, always predicting "positive" scores 0.43 accuracy and 0.60 F1 while being
    clinically useless, so accuracy and F1 are reported but never led with.
    """
    prevalence = cohort.prevalence
    return (
        "chance baselines:\n"
        f"  majority class (always negative): accuracy {1 - prevalence:.3f}, recall 0.000\n"
        f"  always positive:                  accuracy {prevalence:.3f}, "
        f"recall 1.000, f1 {2 * prevalence / (1 + prevalence):.3f}\n"
        f"  random scores:                    roc_auc 0.500, pr_auc {prevalence:.3f}"
    )


def run(cohort: Cohort, include_biopsy: bool = True, seed: int = SEED) -> list[Result]:
    """Every baseline configuration, scrubbed and unscrubbed, for the leakage comparison."""
    results = []
    for model_name in _models(seed):
        for scrub in (True, False):
            results.append(
                evaluate(
                    cohort,
                    model_name,
                    scrub=scrub,
                    include_biopsy=include_biopsy,
                    seed=seed,
                )
            )
    return results


def collection_confound(cohort: Cohort) -> dict[str, float]:
    """How much of the label the *collection* alone explains.

    The two collections are written by different services in different styles, so their text is
    trivially separable -- and their adenopathy prevalences differ. A pooled model can therefore
    score above chance by recognising which dataset a report came from and emitting that dataset's
    base rate, with no clinical reasoning at all. This returns the size of that shortcut so the
    pooled figures can be read with it in view.
    """
    targets = np.asarray(cohort.targets)
    is_adipose = np.asarray([1 if r.collection == "adipose" else 0 for r in cohort.records])
    out = {
        "prevalence_dense": float(targets[is_adipose == 0].mean()) if (is_adipose == 0).any() else 0.0,
        "prevalence_adipose": float(targets[is_adipose == 1].mean()) if is_adipose.any() else 0.0,
    }
    if len(set(is_adipose.tolist())) > 1:
        out["auc_of_collection_alone"] = float(roc_auc_score(targets, is_adipose))
    return out


def cross_collection(
    dense: Cohort, adipose: Cohort, model_name: str, include_biopsy: bool = True, seed: int = SEED
) -> list[dict]:
    """Train on one collection and test on the other: genuine external validation.

    This is the experiment the comparable literature mostly omits -- §2.3 of the research review
    notes its reference study used a single random split with no external cohort. It is also the
    only evaluation here that is immune to both confounds at once: the collections share no
    patients, so grouping is automatic, and a model cannot exploit the prevalence difference when
    the test set is entirely one collection.

    Interpreting a result below 0.5 matters: it does not mean "no signal", it means the signal
    *inverts*. Vocabulary marking a positive in one service's house style marks a negative in the
    other's. Note the two shifts are confounded here and cannot be separated with these data --
    the collections differ in reporting style **and** in how their labels were derived (a curated
    structured field for dense, text mining for adipose).
    """
    pairs = (("dense", dense, "adipose", adipose), ("adipose", adipose, "dense", dense))
    rows = []
    for train_name, train_set, test_name, test_set in pairs:
        if not len(train_set) or not len(test_set):
            continue
        x_train = build_features(train_set.records, include_biopsy, scrub=True)
        x_test = build_features(test_set.records, include_biopsy, scrub=True)
        y_train = np.asarray(train_set.targets)
        y_test = np.asarray(test_set.targets)

        pipeline = _models(seed)[model_name]
        pipeline.fit(x_train, y_train)
        probabilities = pipeline.predict_proba(x_test)[:, 1]
        rows.append(
            {
                "model": model_name,
                "train": train_name,
                "test": test_name,
                "n_train": len(y_train),
                "n_test": len(y_test),
                "test_prevalence": float(y_test.mean()),
                **_score(y_test, probabilities),
            }
        )
    return rows


def report(cohort: Cohort, results: list[Result]) -> str:
    """A printable summary: cohort, chance levels, the confound, and the metric table."""
    header = "  " + " " * 34 + "  ".join(f"{m:<15}" for m in METRICS)
    lines = [
        cohort.summary(),
        "",
        chance_baselines(cohort),
        "",
        length_confound(cohort),
        "",
        f"metrics, mean +/- sd over {len(results[0].folds['roc_auc'])} grouped folds:",
        header,
    ]
    lines += [r.line(METRICS) for r in results]

    scrubbed = {r.model: r for r in results if r.scrubbed}
    leaky = {r.model: r for r in results if not r.scrubbed}
    lines.append("")
    lines.append("leakage gap (unscrubbed minus scrubbed ROC-AUC):")
    for name, honest in scrubbed.items():
        if name in leaky:
            gap = leaky[name].mean("roc_auc") - honest.mean("roc_auc")
            lines.append(f"  {name:34} {gap:+.3f}")
    return "\n".join(lines)
