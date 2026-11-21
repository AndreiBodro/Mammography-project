"""Run every text baseline and persist the metrics.

::

    python -m src.run_text_baseline

Writes ``artifacts/text_baseline_metrics.json``, which is what the technical report quotes. Nothing
here touches the images, so it runs in a couple of minutes on CPU and needs no Kaggle credentials
beyond the metadata already on disk.
"""

import json

from src import cohort as cohort_module
from src import paths
from src import text_baseline as tb

METRICS_NAME = "text_baseline_metrics.json"

MODELS = ("tfidf+logreg", "tfidf+randomforest")

#: The configurations reported. Each is a cohort description plus the kwargs that build it.
CONFIGURATIONS = {
    "pooled_both_tracks": {"label_track": "both"},
    "pooled_histology_labels": {"label_track": "histology"},
    "dense_only": {"label_track": "both", "collections": ("dense",)},
    "adipose_only": {"label_track": "both", "collections": ("adipose",)},
    "all_breasts_ablation": {"label_track": "both", "malignant_only": False},
}


def main() -> dict:
    artifact_dir = paths.artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = artifact_dir / METRICS_NAME
    report: dict = {"cohorts": {}, "cross_collection": [], "notes": {}}

    for name, kwargs in CONFIGURATIONS.items():
        cohort = cohort_module.build(**kwargs)
        entry: dict = {
            "n_breasts": len(cohort),
            "n_patients": len(cohort.patients),
            "prevalence": cohort.prevalence,
            "by_collection": {
                c: sum(1 for r in cohort.records if r.collection == c) for c in ("dense", "adipose")
            },
            "excluded": cohort.excluded,
            "collection_confound": tb.collection_confound(cohort),
            "models": {},
        }
        for model_name in MODELS:
            for scrub in (True, False):
                result = tb.evaluate(cohort, model_name, scrub=scrub, include_biopsy=True)
                key = model_name + ("" if scrub else "_UNSCRUBBED")
                entry["models"][key] = {
                    metric: {"mean": result.mean(metric), "sd": result.std(metric)}
                    for metric in tb.METRICS
                }
        # The honest-vs-leaky difference, which is itself a reported result.
        for model_name in MODELS:
            honest = entry["models"][model_name]["roc_auc"]["mean"]
            leaky = entry["models"][model_name + "_UNSCRUBBED"]["roc_auc"]["mean"]
            entry["models"][model_name]["leakage_gap_roc_auc"] = leaky - honest
        report["cohorts"][name] = entry
        print(f"{name}: n={len(cohort)} prevalence={cohort.prevalence:.1%}")

    dense = cohort_module.build(label_track="both", collections=("dense",))
    adipose = cohort_module.build(label_track="both", collections=("adipose",))
    for model_name in MODELS:
        report["cross_collection"] += tb.cross_collection(dense, adipose, model_name)

    report["notes"] = {
        "splits": "5 x 5 repeated StratifiedGroupKFold grouped on the namespaced patient id",
        "primary_metric": (
            "pr_auc, because at 25-45% prevalence accuracy and f1 are beaten by trivial "
            "constant predictors"
        ),
        "scrubbing": (
            "nodal sentences removed with an empty marker, so neither the redaction token nor "
            "the count of removed sentences can be learned"
        ),
        "collection_confound": (
            "report text identifies its collection at AUC 1.000 and the two collections differ in "
            "prevalence, so pooled figures include a shortcut worth the auc_of_collection_alone "
            "recorded per cohort; per-collection and cross-collection figures are confound-free"
        ),
        "label_provenance": (
            "dense labels come from the curated Mass_Associated features field, adipose labels are "
            "mined from Romanian free text, so cross-collection transfer conflates domain shift "
            "with label-definition shift"
        ),
    }

    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {metrics_path}")
    return report


if __name__ == "__main__":
    main()
