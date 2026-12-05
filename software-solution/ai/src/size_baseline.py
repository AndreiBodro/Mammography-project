"""Tumour size, read out of the report prose, as a branch.

Size is the strongest classical predictor of nodal spread and it is the one major predictor RDBMC
does **not** publish as a column: ``metadata.csv`` codes shape, margin, quadrant and BI-RADS, but
no diameter. It is in the reports, in millimetres, for almost every breast. The text branch
already reads those reports and scores PR-AUC 0.700, so this branch tests something narrower than
"does the text help": TF-IDF sees ``22`` as a token like any other, with no notion that 40 is
larger than 22, and this asks whether handing the model the *magnitude* adds anything the bag of
words does not already carry.

**The trap this module exists to avoid, found before any model was fitted.** Of the clauses in
this cohort's reports that carry a measurement, 118 are about lymph nodes rather than about the
tumour: *"Adenopatie axilara dreapta de 42 mm"*, *"cea mai mare de 40mm ax lung"*, cortical
thicknesses. A naive "largest number of millimetres in the report" feature reads those, and that
number is not a predictor of the label, it very nearly *is* the label. A first screen taken that
way showed positive rates of 19%, 38% and 54% across size tertiles, and the gradient was partly
the nodal clauses. Nothing in this module uses an unredacted measurement, and the unredacted
figure is scored below only as a demonstration of the size of the trap.

**Why clause level rather than :func:`src.labels.scrub_nodal`.** The project's established
redaction deletes whole sentences, which is right for bag-of-words input and wrong here. A
Romanian radiologist routinely describes the mass and the axilla in one sentence, so deleting the
sentence deletes the tumour's diameter too, and deletes it *selectively*: after sentence
scrubbing only 71 of 114 breasts still have a measurement and the 43 that lose theirs are 53.5%
positive against a cohort prevalence of 37.7%. The missingness indicator would then be a label
proxy, which is exactly the failure mode the pathology branch checked itself for. Dropping only
the clauses that mention a node, with the same vocabulary via :func:`src.labels.mentions_nodal`,
keeps 109 of 114 breasts and leaves the 5 without a measurement at 40.0% positive, which is the
prevalence. The admissibility of what remains is the text branch's own: a diameter measured on
the mammogram, written before any nodal specimen existed.

**What to expect, stated before the run.** The gradient survives redaction but is weaker than the
screen suggested, and weaker than the pathology branch's:

=====================  =============================  ==============
Feature                Positive rate by tertile       Coverage
=====================  =============================  ==============
largest lesion, mm     27.8% / 38.9% / 45.9%          109 of 114
Nottingham grade       28.1% / 46.2% / 78.6%          106 of 114
BI-RADS (refused)      15.8% / 42.1%                  114 of 114
=====================  =============================  ==============

So the honest prediction is a small effect that this cohort may not resolve, somewhere between
BI-RADS, which lost, and grade, which did not. Writing that down first is the point: the tertiles
above were computed on all 114 breasts, so they are a screen rather than a result, and the paired
test below is what decides.

**Four arms, and one primary endpoint.** ``size_only`` is the branch; ``t_stage`` asks whether the
clinical thresholds (T1 up to 20mm, T2 to 50mm, T3 beyond) beat the raw diameter, since staging
treats size as categorical; ``size_grade`` puts the two cheapest columns the project has found
into one model; ``lesion_clause`` repeats the branch off a stricter extractor, so that a verdict
is a verdict on tumour size rather than on one regex. The primary endpoint, fixed before running,
is **text + size_only against text alone**, paired over the 25 shared folds. The other eight
comparisons are secondary and a Bonferroni threshold over all nine is 0.0056.

Imputation is the cohort median with a companion indicator, label-free and transductive, matching
:mod:`src.tabular_baseline` and :mod:`src.pathology_baseline`.

    python -m src.size_baseline              # extraction coverage and the three arms
    python -m src.size_baseline --fusion     # and every fused comparison
    python -m src.size_baseline --show 12    # print what the extractor found, to audit it
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src import cohort as cohort_module
from src import fusion, labels, paths, reports, text_baseline
from src.pathology_baseline import coefficients, evaluate, score_mean
from src.pooling_probe import _paired

#: Clause boundaries. Finer than a sentence on purpose: the unit a nodal mention disqualifies.
_CLAUSE = re.compile(r"[.;,\n]")

#: ``22 mm``, ``2,5 cm``, ``13/9,5mm``, ``30 x 24 mm``. The second number of a pair is the shorter
#: axis of the same lesion, so both are read and the larger one wins, which is how a radiologist
#: quotes a tumour's size.
_MEASUREMENT = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:[x×/]\s*(\d+(?:[.,]\d+)?)\s*)?(mm|cm)\b", re.IGNORECASE
)

#: Below 1mm is a typo or a cortical fraction; above 200mm is not a breast lesion. The largest
#: value this cohort actually yields is 110mm, so the ceiling only guards against parse errors.
MIN_MM, MAX_MM = 1.0, 200.0

#: Words that name a lesion, for the stricter extractor. A radiologist often splits the noun from
#: its measurement across a comma (``opacitate ... , cu dimensiunea de 22 mm``), so the preceding
#: clause's noun carries forward by one clause.
_LESION = re.compile(
    r"opacitat\w*|nodul\w*|formatiun\w*|masa\b|leziun\w*|tumor\w*|chist\w*|distorsiun\w*|arie\b",
    re.IGNORECASE,
)

#: AJCC primary-tumour thresholds. T1 is up to 20mm, T2 above 20 and up to 50, T3 beyond 50.
T1_MM, T2_MM = 20.0, 50.0


def measurements_mm(fragment: str) -> list[float]:
    """Every length in a fragment, in millimetres, with both axes of a quoted pair."""
    found: list[float] = []
    for long_axis, short_axis, unit in _MEASUREMENT.findall(fragment):
        scale = 10.0 if unit.lower() == "cm" else 1.0
        for raw in (long_axis, short_axis):
            if not raw:
                continue
            value = float(raw.replace(",", ".")) * scale
            if MIN_MM <= value <= MAX_MM:
                found.append(value)
    return found


def largest_lesion_mm(
    text: str, redact_nodal: bool = True, require_lesion: bool = False
) -> float | None:
    """The largest lesion diameter in a breast's report text, or ``None`` if none is stated.

    Clauses mentioning a node are dropped entirely rather than mined, so a 42mm adenopathy can
    never present itself as a 42mm tumour. ``redact_nodal=False`` exists only to quantify what
    that redaction is worth and must not be used as a feature; see the module docstring.

    ``require_lesion`` is the stricter reading: a measurement counts only where a lesion is named
    in its own clause or the one before it. It is a sensitivity check on the extractor rather
    than a better extractor, since it trades 28 breasts of coverage for the precision.
    """
    sizes: list[float] = []
    named_before = False
    for raw_clause in _CLAUSE.split(text or ""):
        clause = reports.normalise(raw_clause)
        if redact_nodal and labels.mentions_nodal(raw_clause):
            named_before = False
            continue
        names_lesion = bool(_LESION.search(clause))
        if not require_lesion or names_lesion or named_before:
            sizes += measurements_mm(clause)
        named_before = names_lesion
    return max(sizes) if sizes else None


#: The branch: a diameter and the indicator saying whether it was found.
SIZE_ONLY = ("size_mm", "size_missing")

#: The same information as clinical stage rather than as a number.
T_STAGE = ("t1", "t2", "t3", "size_missing")

#: The two cheapest columns this project has turned up, together.
SIZE_GRADE = ("size_mm", "size_missing", "grade", "grade_missing")

#: The same branch off the stricter extractor. A sensitivity check, so that a refusal is a refusal
#: of tumour size and not of one regex: if the loose and strict readings agree, the extractor is
#: not what decided the verdict.
LESION_CLAUSE = ("lesion_mm", "lesion_missing")

ARMS = ("size_only", "t_stage", "size_grade", "lesion_clause")

#: Not arms. The first two ask whether the indicator rather than the diameter carries the branch,
#: as the pathology branch asked of its own. The third is the trap, scored to show its size, and
#: is never a candidate model.
DIAGNOSTIC = {
    "size, no indicator": ("size_mm",),
    "indicator alone": ("size_missing",),
    "unredacted size (NOT a candidate)": ("size_unredacted",),
}


def _p(value: float) -> str:
    """A p-value never prints as 0.0000: that claims a precision the test cannot deliver."""
    return "p < 0.0001" if value < 0.0001 else f"p = {value:.4f}"


def sizes_for(
    records: list, redact_nodal: bool = True, require_lesion: bool = False
) -> list[float | None]:
    """The extracted diameter for each record, from the text the text branch itself reads."""
    return [
        largest_lesion_mm(
            record.features_text(include_biopsy=True),
            redact_nodal=redact_nodal,
            require_lesion=require_lesion,
        )
        for record in records
    ]


def build_frame(records: list) -> dict[str, np.ndarray]:
    """Every column the arms draw on, built once so the arms are subsets of one matrix."""
    frame: dict[str, list[float]] = {}
    found = sizes_for(records)
    observed = [value for value in found if value is not None]
    median = float(np.median(observed)) if observed else 0.0

    frame["size_mm"] = [value if value is not None else median for value in found]
    frame["size_missing"] = [0.0 if value is not None else 1.0 for value in found]
    frame["t1"] = [1.0 if v is not None and v <= T1_MM else 0.0 for v in found]
    frame["t2"] = [1.0 if v is not None and T1_MM < v <= T2_MM else 0.0 for v in found]
    frame["t3"] = [1.0 if v is not None and v > T2_MM else 0.0 for v in found]

    # The diagnostic column, deliberately built the wrong way: no clause is redacted, so a nodal
    # measurement is free to present itself as the tumour's size.
    unredacted = sizes_for(records, redact_nodal=False)
    unredacted_median = float(np.median([v for v in unredacted if v is not None]) or 0.0)
    frame["size_unredacted"] = [
        value if value is not None else unredacted_median for value in unredacted
    ]

    strict = sizes_for(records, require_lesion=True)
    strict_median = float(np.median([value for value in strict if value is not None]))
    frame["lesion_mm"] = [value if value is not None else strict_median for value in strict]
    frame["lesion_missing"] = [0.0 if value is not None else 1.0 for value in strict]

    grades = [r.pathology.grade for r in records]
    grade_median = float(np.median([g for g in grades if g is not None]))
    frame["grade"] = [float(g) if g is not None else grade_median for g in grades]
    frame["grade_missing"] = [0.0 if g is not None else 1.0 for g in grades]

    lengths = {len(values) for values in frame.values()}
    assert lengths == {len(records)}, f"ragged frame: {lengths}"
    return {name: np.asarray(values, dtype=np.float64) for name, values in frame.items()}


def select(frame: dict[str, np.ndarray], names: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    """A design matrix of named columns out of the shared frame, in the order given."""
    absent = [name for name in names if name not in frame]
    if absent:
        raise KeyError(f"columns this cohort does not have: {absent}")
    return np.column_stack([frame[name] for name in names]), list(names)


def arm_matrix(frame: dict[str, np.ndarray], arm: str) -> tuple[np.ndarray, list[str]]:
    """One arm's design matrix."""
    columns = {
        "size_only": SIZE_ONLY,
        "t_stage": T_STAGE,
        "size_grade": SIZE_GRADE,
        "lesion_clause": LESION_CLAUSE,
    }
    return select(frame, columns[arm])


def coverage(records: list, targets: np.ndarray) -> str:
    """Extraction coverage, and the check that a failed extraction is not a label in disguise."""
    found = sizes_for(records)
    present = [v for v in found if v is not None]
    missing_targets = [t for value, t in zip(found, targets) if value is None]
    sentence_scrubbed = [
        largest_lesion_mm(labels.scrub_nodal(r.features_text(include_biopsy=True)))
        for r in records
    ]
    found_line = (
        f"  size found for {len(present)}/{len(records)} breasts   "
        f"median {np.median(present):.0f}mm, range {min(present):.0f}-{max(present):.0f}mm"
    )
    if missing_targets:
        missing_line = (
            f"  the {len(missing_targets)} without one are {np.mean(missing_targets):.1%} "
            f"positive against a prevalence of {np.mean(targets):.1%}"
        )
    else:
        missing_line = "  every breast has a measurement"
    kept = sum(1 for value in sentence_scrubbed if value is not None)
    scrub_line = (
        f"  sentence-level scrubbing would have left {kept}/{len(records)}, "
        f"which is why this module redacts clauses"
    )
    return f"{found_line}\n{missing_line}\n{scrub_line}"


def screen(records: list, targets: np.ndarray) -> dict[str, dict]:
    """Positive rate by size tertile for each reading of the text, before any model is fitted.

    Descriptive and computed on all 114 breasts, so it ranks candidates and states expectations;
    it is never a result. The three rows exist to be compared with each other: the unredacted row
    is what a naive extractor sees, and the gap between it and the redacted row is the nodal
    clauses leaking into what calls itself a tumour measurement.
    """
    readings = {
        "clause-redacted (the branch)": sizes_for(records),
        "lesion clauses only": sizes_for(records, require_lesion=True),
        "unredacted (NOT a candidate)": sizes_for(records, redact_nodal=False),
        "sentence-scrubbed": [
            largest_lesion_mm(labels.scrub_nodal(r.features_text(include_biopsy=True)))
            for r in records
        ],
    }
    out: dict[str, dict] = {}
    for name, found in readings.items():
        pairs = sorted(
            (value, int(target)) for value, target in zip(found, targets) if value is not None
        )
        third = len(pairs) // 3
        tertiles = [pairs[:third], pairs[third : 2 * third], pairs[2 * third :]]
        missing = [int(t) for value, t in zip(found, targets) if value is None]
        out[name] = {
            "coverage": len(pairs),
            "tertile_positive_rate": [
                float(np.mean([t for _, t in chunk])) for chunk in tertiles
            ],
            "tertile_bounds_mm": [[chunk[0][0], chunk[-1][0]] for chunk in tertiles],
            "missing_count": len(missing),
            "missing_positive_rate": float(np.mean(missing)) if missing else None,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", action="store_true", help="combine with text and image too")
    parser.add_argument("--show", type=int, default=0, help="print N extractions, to audit them")
    parser.add_argument(
        "--image-metrics",
        default=str(paths.artifact_dir() / "image_baseline_metrics_768.json"),
        help="the adopted image run, for the comparison that matters",
    )
    args = parser.parse_args()

    built = cohort_module.build(label_track="both", collections=("dense",))
    targets = np.asarray(built.targets)
    breast_ids = [record.breast_id for record in built.records]
    frame = build_frame(built.records)

    print(f"{len(built)} breasts")
    print(coverage(built.records, targets))
    print(f"  chance PR-AUC at this prevalence is {built.prevalence:.3f}")

    if args.show:
        print("\n=== what the extractor found, for auditing ===")
        for record in built.records[: args.show]:
            text = record.features_text(include_biopsy=True)
            clean = largest_lesion_mm(text)
            raw = largest_lesion_mm(text, redact_nodal=False)
            flag = "  <- nodal clause dropped" if clean != raw else ""
            print(
                f"  {record.breast_id:16} redacted "
                f"{'none' if clean is None else f'{clean:5.1f}mm'}   "
                f"unredacted {'none' if raw is None else f'{raw:5.1f}mm'}{flag}"
            )

    print("\n=== the screen, before any model: positive rate by size tertile ===")
    screened = screen(built.records, targets)
    for name, row in screened.items():
        rates = " / ".join(f"{value:.1%}" for value in row["tertile_positive_rate"])
        missing = (
            f"{row['missing_count']} without a size at {row['missing_positive_rate']:.1%}"
            if row["missing_count"]
            else "none missing"
        )
        print(f"  {name:30} {rates}   coverage {row['coverage']}/{len(built)}   {missing}")

    payload: dict = {
        "cohort": {"breasts": len(built), "prevalence": built.prevalence},
        "columns": list(frame),
        "sizes_mm": [v for v in sizes_for(built.records)],
        "screen": screened,
        "arms": {},
    }
    out_of_fold: dict[str, dict[int, dict[str, float]]] = {}

    print("\n=== each arm alone, 25 folds ===")
    for arm in ARMS:
        matrix, names = arm_matrix(frame, arm)
        result, oof = evaluate(matrix, targets, built.groups, breast_ids)
        out_of_fold[arm] = oof
        payload["arms"][arm] = {
            "features": names,
            "roc_auc": result["roc_auc"],
            "pr_auc": result["pr_auc"],
        }
        print(
            f"  {arm:12} {len(names):2} features   "
            f"ROC {np.mean(result['roc_auc']):.3f} +/- {np.std(result['roc_auc']):.3f}   "
            f"PR {np.mean(result['pr_auc']):.3f} +/- {np.std(result['pr_auc']):.3f}"
        )

    print("\n=== diagnostics: the indicator, and what redaction costs ===")
    payload["diagnostic"] = {}
    for label, columns in DIAGNOSTIC.items():
        matrix, names = select(frame, columns)
        result, _ = evaluate(matrix, targets, built.groups, breast_ids)
        payload["diagnostic"][label] = {
            "features": names,
            "roc_auc": result["roc_auc"],
            "pr_auc": result["pr_auc"],
        }
        print(
            f"  {label:36} ROC {np.mean(result['roc_auc']):.3f}   "
            f"PR {np.mean(result['pr_auc']):.3f}"
        )

    print("\n=== what the branch leans on (in-sample, for reading only) ===")
    matrix, names = arm_matrix(frame, "size_grade")
    for name, weight in coefficients(matrix, targets, names):
        print(f"  {name:20} {weight:+.3f}")

    if args.fusion:
        text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True)
        _, image_oof = fusion.load_image_out_of_fold(Path(args.image_metrics), "resnet50")

        adopted, note = fusion.evaluate(built, text.out_of_fold, image_oof)
        by_combiner = {r.combiner: r for r in adopted}
        text_folds = by_combiner["text_only"].folds["pr_auc"]
        adopted_folds = by_combiner["mean"].folds["pr_auc"]
        print(f"\n{note}")
        print(
            f"\n=== the two baselines this has to beat ===\n"
            f"  text alone                     PR {np.nanmean(text_folds):.3f}\n"
            f"  text + image (adopted)         PR {np.nanmean(adopted_folds):.3f}"
        )

        print("\n=== fused, paired over the shared folds ===")
        print("  the primary endpoint is the first row; Bonferroni over all nine is p < 0.0056")
        for arm in ARMS:
            pair, _ = fusion.evaluate(built, text.out_of_fold, out_of_fold[arm])
            mean_folds = {r.combiner: r for r in pair}["mean"].folds["pr_auc"]
            delta, better, compared, pvalue = _paired(text_folds, mean_folds)
            print(
                f"  text + {arm:12} PR {np.nanmean(mean_folds):.3f}   "
                f"{delta:+.4f} vs text          better on {better}/{compared}  {_p(pvalue)}"
            )
            payload["arms"][arm]["text_plus_arm_pr_auc"] = mean_folds

            three = score_mean(built, [text.out_of_fold, image_oof, out_of_fold[arm]])
            delta, better, compared, pvalue = _paired(adopted_folds, three["pr_auc"])
            print(
                f"  text + image + {arm:12} PR {np.mean(three['pr_auc']):.3f}   "
                f"{delta:+.4f} vs adopted  better on {better}/{compared}  {_p(pvalue)}"
            )
            payload["arms"][arm]["three_way_pr_auc"] = three["pr_auc"]

        # The same comparison the pathology branch ended on: a branch that costs nothing, against
        # 45 minutes of GPU, each used the same way beside the same text branch on the same folds.
        size_folds = payload["arms"]["size_only"]["text_plus_arm_pr_auc"]
        delta, better, compared, pvalue = _paired(size_folds, adopted_folds)
        print(
            "\n=== a regex against the image branch ===\n"
            f"  text + image  minus  text + size_only   {delta:+.4f}   "
            f"image better on {better}/{compared}  {_p(pvalue)}"
        )
        payload["baselines"] = {"text_pr_auc": text_folds, "adopted_pr_auc": adopted_folds}

    target = paths.artifact_dir() / "size_metrics.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
