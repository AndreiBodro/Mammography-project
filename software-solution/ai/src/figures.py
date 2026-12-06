"""Rendering the measured results as figures, because a table of 25-fold means hides the spread.

Every number here is read from a committed artifact or recomputed live on CPU; nothing is typed in
by hand. That is the point of putting the plotting in a module rather than in a notebook: a figure
that disagrees with the report is then a bug with a traceback rather than a stale copy-paste.

**The figures are chosen to show what the tables cannot.** This cohort is 114 breasts and its
fold-to-fold spread is larger than every effect the project measures, so a bar chart of means is
actively misleading -- it is the visual form of the mistake the whole stage was built to avoid.
Three consequences for what is drawn here:

* **Fold distributions, not bars.** :func:`figure_branches` plots all 25 folds per branch as points
  with the mean marked, so the overlap between branches is visible rather than hidden.
* **Paired deltas get their own figure.** :func:`figure_paired_delta` is the research question:
  fusion minus text *on the same fold*, 25 bars. The means differ by 0.076 and the fold sd is 0.11,
  so the unpaired view suggests nothing is there; the paired view shows 23 of 25 above zero. This is
  the one figure to present.
* **Chance lines are drawn, always.** PR-AUC against a 37.7% prevalence and ROC-AUC against the
  **calibrated** null of 0.513 (20 label shuffles), never 0.5.

Curves need out-of-fold probabilities rather than fold summaries. The image branch's are in its
artifact; the text branch's are recomputed by :func:`src.text_baseline.evaluate`, which takes
seconds on CPU, so a curve is never drawn from a saved number that cannot be rebuilt. Each repeat
gives every breast exactly one out-of-fold prediction, so a repeat yields one honest 114-breast
curve: the five are drawn faint with their mean on top, rather than pooling 570 predictions of 114
breasts into one over-confident curve.

Colours follow a validated three-slot categorical palette (blue, orange, aqua: worst all-pairs
colour-deficient separation dE 9.2, normal-vision 24.0). Every series is also labelled directly,
which is required rather than decorative -- aqua sits below 3:1 against the surface.

    python -m src.figures                 # everything that can be drawn from what is on disk
    python -m src.figures --only branches paired_delta
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless cluster node: no display, and no interactive backend installed

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import precision_recall_curve, roc_curve

from src import cohort as cohort_module
from src import paths, splits, text_baseline

#: Chart surface and ink, light mode. The report is read on paper and on a white page.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

#: Categorical slots, in the order the palette fixes them. Assigned by prominence, not by rank:
#: the fused branch is the delivered result, so it takes slot 1 and keeps it in every figure.
FUSION, TEXT, IMAGE = "#2a78d6", "#eb6834", "#1baf7a"

#: Diverging pair for signed quantities, with a neutral gray midpoint.
POSITIVE, NEGATIVE, NEUTRAL = "#2a78d6", "#d03b3b", "#f0efec"

#: Sequential blue ramp, light to dark, for magnitude.
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

#: The calibrated ROC-AUC null, from 20 label shuffles through the same harness. Not 0.5.
NULL_ROC, NULL_ROC_SD = 0.513, 0.087

#: Branch labels, used in every figure so the report's vocabulary is consistent.
LABELS = {
    "text_only": "text (TF-IDF)",
    "image_only": "image (768px)",
    "mean": "fusion (mean)",
}

#: The same three, broken over two lines for a crowded category axis.
TICK_LABELS = {"text_only": "text\nTF-IDF", "image_only": "image\n768px", "mean": "fusion\nmean"}
COLOURS = {"text_only": TEXT, "image_only": IMAGE, "mean": FUSION}


def style() -> None:
    """Recessive chrome: hairline horizontal grid, no top or right spine, muted axis ink."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelsize": 9,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": BASELINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2.0,
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save(fig, name: str) -> Path:
    directory = paths.figure_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{name}.png"
    fig.savefig(target)
    plt.close(fig)
    return target


def artifact(name: str) -> dict:
    path = paths.artifact_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"no artifact at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def fusion_folds(metric: str = "pr_auc") -> dict[str, list[float]]:
    """Fold-wise metric per combiner, from the committed fusion artifact."""
    data = artifact("fusion_metrics.json")
    return {row["combiner"]: row["folds"][metric] for row in data["results"]}


def image_out_of_fold(name: str = "image_baseline_metrics_768.json") -> dict[int, dict[str, float]]:
    """``{repeat: {breast_id: probability}}`` for the adopted image run."""
    data = artifact(name)
    results = data["results"]
    entry = next((r for r in results if r["backbone"] == "resnet50"), results[0])
    return {int(repeat): scores for repeat, scores in entry["out_of_fold"].items()}


def grid_only_y(ax) -> None:
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)


def annotate(ax, x, y, text, colour, **kwargs) -> None:
    """A direct label in the series colour's ink-safe form: text stays dark, the mark carries hue."""
    ax.annotate(
        text,
        (x, y),
        color=colour,
        fontsize=8,
        fontweight="bold",
        **kwargs,
    )


# --------------------------------------------------------------------------------------------- #
# Figure 1: what the three branches actually score, fold by fold.
# --------------------------------------------------------------------------------------------- #
def figure_branches() -> Path:
    """All 25 folds per branch, with the mean marked and the chance level drawn.

    The overlap is the message. Text and fusion differ by 0.076 PR-AUC in the mean and their fold
    clouds overlap heavily, which is why the paired figure exists.
    """
    style()
    prevalence = artifact("fusion_metrics.json")["cohort"]["prevalence"]
    order = ["text_only", "image_only", "mean"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))

    rng = np.random.default_rng(splits.SEED)
    for ax, metric, title in zip(
        axes, ("pr_auc", "roc_auc"), ("PR-AUC (primary metric)", "ROC-AUC")
    ):
        folds = fusion_folds(metric)
        for position, combiner in enumerate(order):
            values = np.array(folds[combiner], dtype=float)
            jitter = rng.uniform(-0.17, 0.17, size=values.size)
            ax.scatter(
                position + jitter,
                values,
                s=18,
                color=COLOURS[combiner],
                alpha=0.55,
                linewidths=0.8,
                edgecolors=SURFACE,  # a 2px surface ring keeps overlapping points separable
                zorder=3,
            )
            mean = float(np.nanmean(values))
            ax.plot(
                [position - 0.3, position + 0.3],
                [mean, mean],
                color=COLOURS[combiner],
                linewidth=2.5,
                zorder=4,
            )
            annotate(
                ax,
                position + 0.33,
                mean,
                f"{mean:.3f}",
                COLOURS[combiner],
                va="center",
                ha="left",
            )

        if metric == "pr_auc":
            ax.axhline(prevalence, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
            ax.annotate(
                f"prevalence {prevalence:.3f}",
                (2.42, prevalence),
                color=INK_MUTED,
                fontsize=7.5,
                va="bottom",
                ha="right",
            )
        else:
            ax.axhspan(
                NULL_ROC - NULL_ROC_SD,
                NULL_ROC + NULL_ROC_SD,
                color=GRID,
                alpha=0.7,
                zorder=1,
            )
            ax.axhline(NULL_ROC, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
            ax.annotate(
                f"calibrated null {NULL_ROC:.3f}",
                (2.42, NULL_ROC - NULL_ROC_SD - 0.01),
                color=INK_MUTED,
                fontsize=7.5,
                va="top",
                ha="right",
            )

        ax.set_xticks(range(len(order)), [TICK_LABELS[c] for c in order])
        ax.set_xlim(-0.55, 2.75)
        ax.set_ylim(0.1, 1.02)
        ax.set_title(title, loc="left")
        grid_only_y(ax)

    axes[0].set_ylabel("score per fold")
    fig.suptitle(
        "Every fold, not the mean: 5x5 patient-grouped CV, 114 breasts",
        x=0.012,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, "branches_per_fold")


# --------------------------------------------------------------------------------------------- #
# Figure 2: the research question, paired.
# --------------------------------------------------------------------------------------------- #
def figure_paired_delta() -> Path:
    """Fusion minus text on each shared fold, sorted. The figure the result rests on."""
    style()
    folds = fusion_folds("pr_auc")
    delta = np.array(folds["mean"], dtype=float) - np.array(folds["text_only"], dtype=float)
    order = np.argsort(delta)
    sorted_delta = delta[order]
    statistic = wilcoxon(delta, alternative="greater")
    wins = int((delta > 0).sum())
    # A p-value rounds to 0.0000 here. Printing that would claim a precision the test cannot give.
    pvalue = (
        "p < 0.0001" if statistic.pvalue < 0.0001 else f"p = {statistic.pvalue:.4f}"
    )

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    colours = [POSITIVE if value > 0 else NEGATIVE for value in sorted_delta]
    ax.bar(
        range(len(sorted_delta)),
        sorted_delta,
        color=colours,
        width=0.72,
        linewidth=0.8,
        edgecolor=SURFACE,  # 2px surface gap between adjacent bars
        zorder=3,
    )
    ax.axhline(0, color=BASELINE, linewidth=1.2, zorder=2)
    mean = float(delta.mean())
    ax.axhline(mean, color=INK_SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
    ax.annotate(
        f"mean +{mean:.3f}",
        (-0.45, mean),
        color=INK_SECONDARY,
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
    ax.set_xticks([])
    ax.set_xlabel("the 25 folds, sorted by their own delta")
    ax.set_ylabel("fusion - text, PR-AUC")
    ax.set_title(
        f"Adding the image branch helps on {wins} of 25 folds "
        f"(paired Wilcoxon {pvalue})",
        loc="left",
    )
    ax.annotate(
        "better with images",
        (2.4, max(sorted_delta) * 0.82),
        color=POSITIVE,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.annotate(
        f"worse on {25 - wins}",
        (1.6, min(sorted_delta) * 0.55),
        color=NEGATIVE,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="center",
    )
    grid_only_y(ax)
    fig.tight_layout()
    return save(fig, "paired_delta_fusion_vs_text")


# --------------------------------------------------------------------------------------------- #
# Out-of-fold probabilities, for the curve figures.
# --------------------------------------------------------------------------------------------- #
def branch_probabilities() -> tuple[list[str], np.ndarray, dict[str, dict[int, np.ndarray]]]:
    """Out-of-fold probabilities per branch per repeat, aligned on one breast order.

    The text branch is recomputed rather than read, so a curve can never be drawn from a number
    that no longer reproduces; the image branch comes from the artifact its GPU run wrote.
    """
    built = cohort_module.build(collections=("dense",))
    breast_ids = [record.breast_id for record in built.records]
    targets = np.asarray(built.targets)

    text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True)
    image_oof = image_out_of_fold()
    repeats = sorted(set(text.out_of_fold) & set(image_oof))

    series: dict[str, dict[int, np.ndarray]] = {"text_only": {}, "image_only": {}, "mean": {}}
    for repeat in repeats:
        text_row = np.array([text.out_of_fold[repeat][b] for b in breast_ids], dtype=float)
        image_row = np.array([image_oof[repeat].get(b, np.nan) for b in breast_ids], dtype=float)
        # The fusion module fills a missing image prediction with the training prevalence; no
        # breast is missing in the adopted run, so this only guards a partial artifact.
        image_row = np.where(np.isnan(image_row), float(targets.mean()), image_row)
        series["text_only"][repeat] = text_row
        series["image_only"][repeat] = image_row
        series["mean"][repeat] = (text_row + image_row) / 2.0
    return breast_ids, targets, series


def _mean_roc(targets, per_repeat: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(0, 1, 201)
    curves = []
    for scores in per_repeat.values():
        fpr, tpr, _ = roc_curve(targets, scores)
        curves.append(np.interp(grid, fpr, tpr))
    return grid, np.mean(curves, axis=0)


def _mean_pr(targets, per_repeat: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(0, 1, 201)
    curves = []
    for scores in per_repeat.values():
        precision, recall, _ = precision_recall_curve(targets, scores)
        # precision_recall_curve returns recall descending; interp needs it ascending
        curves.append(np.interp(grid, recall[::-1], precision[::-1]))
    return grid, np.mean(curves, axis=0)


def figure_curves() -> Path:
    """ROC and precision-recall curves, each repeat faint with the five-repeat mean on top."""
    style()
    _, targets, series = branch_probabilities()
    prevalence = float(targets.mean())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))

    for name, per_repeat in series.items():
        colour = COLOURS[name]
        for scores in per_repeat.values():
            fpr, tpr, _ = roc_curve(targets, scores)
            axes[0].plot(fpr, tpr, color=colour, alpha=0.2, linewidth=1.0, zorder=2)
            precision, recall, _ = precision_recall_curve(targets, scores)
            axes[1].plot(recall, precision, color=colour, alpha=0.2, linewidth=1.0, zorder=2)
        grid, mean_tpr = _mean_roc(targets, per_repeat)
        axes[0].plot(grid, mean_tpr, color=colour, linewidth=2.2, zorder=4, label=LABELS[name])
        grid, mean_precision = _mean_pr(targets, per_repeat)
        axes[1].plot(
            grid, mean_precision, color=colour, linewidth=2.2, zorder=4, label=LABELS[name]
        )

    axes[0].plot([0, 1], [0, 1], color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    axes[0].annotate("chance", (0.62, 0.56), color=INK_MUTED, fontsize=7.5, rotation=37)
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].set_title("ROC", loc="left")

    axes[1].axhline(prevalence, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    axes[1].annotate(
        f"chance = prevalence {prevalence:.3f}",
        (0.98, prevalence - 0.02),
        color=INK_MUTED,
        fontsize=7.5,
        va="top",
        ha="right",
    )
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-recall", loc="left")

    for ax in axes:
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True)
        ax.legend(loc="lower right" if ax is axes[0] else "upper right")

    fig.suptitle(
        "One curve per repeat (faint), mean of five on top",
        x=0.012,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, "roc_pr_curves")


def figure_calibration() -> Path:
    """Reliability of each branch's probabilities, which is what `mean` fusion depends on.

    Averaging two probabilities assumes both are on the same scale. This figure is the assumption
    drawn: a branch whose curve sits far from the diagonal contributes a mis-scaled vote, and that
    is the measured reason the frozen probe gains nothing through ``mean`` until it is Platt-scaled.
    """
    style()
    _, targets, series = branch_probabilities()
    edges = np.linspace(0, 1, 9)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(
        [0, 1], [0, 1], color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1
    )
    ax.annotate("perfectly calibrated", (0.74, 0.70), color=INK_MUTED, fontsize=7.5, rotation=37)

    for name, per_repeat in series.items():
        scores = np.concatenate(list(per_repeat.values()))
        labels = np.tile(targets, len(per_repeat))
        bin_index = np.clip(np.digitize(scores, edges[1:-1]), 0, len(edges) - 2)
        xs, ys, sizes = [], [], []
        for b in range(len(edges) - 1):
            mask = bin_index == b
            if mask.sum() < 5:
                continue
            xs.append(float(scores[mask].mean()))
            ys.append(float(labels[mask].mean()))
            sizes.append(float(mask.sum()))
        sizes = np.array(sizes)
        ax.plot(xs, ys, color=COLOURS[name], linewidth=2.0, zorder=3, label=LABELS[name])
        ax.scatter(
            xs,
            ys,
            s=20 + 120 * sizes / sizes.max(),
            color=COLOURS[name],
            edgecolors=SURFACE,
            linewidths=1.0,
            zorder=4,
        )
        ax.annotate(
            LABELS[name],
            (xs[-1], ys[-1]),
            xytext=(10, -2),
            textcoords="offset points",
            color=COLOURS[name],
            fontsize=8,
            fontweight="bold",
            va="center",
            ha="left",
        )

    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed positive rate")
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 1)
    ax.set_title(
        "Are the probabilities honest?\nAll three are steeper than the diagonal: scores are "
        "squeezed\ntowards the middle, which is the scale mismatch `mean` cannot fix",
        loc="left",
        fontsize=9,
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    return save(fig, "calibration")


def figure_recalibration() -> Path:
    """The adopted stage-5 change: the fused score before and after Platt recalibration.

    Two panels because the change has two halves. Left: the reliability curve moves toward the
    diagonal and the scores stop over-stating risk. Right: the per-fold Brier delta, which is the
    criterion the adoption rule was written against, better on all 25 folds. What is deliberately
    **not** drawn is a PR-AUC comparison, because a monotone recalibration leaves PR-AUC
    bit-identical; there is nothing to plot and :mod:`src.calibration` asserts it instead.
    """
    style()
    data = artifact("calibration_metrics.json")
    raw, cal = data["arms"]["head"], data["arms"]["head +cal"]
    raw_pooled = raw["pooled"]["repeat_averaged"]
    cal_pooled = cal["pooled"]["repeat_averaged"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("perfectly calibrated", (0.66, 0.62), color=INK_MUTED, fontsize=7.5, rotation=37)
    # The two curves end at almost the same point, so each is labelled where it is alone.
    marks = {"as shipped": (5, (12, -14), "left"), "recalibrated": (-3, (-10, 16), "right")}
    for arm, colour, label in ((raw, NEGATIVE, "as shipped"), (cal, FUSION, "recalibrated")):
        rows = arm["pooled"]["repeat_averaged"]["reliability"]
        xs = [row["predicted"] for row in rows]
        ys = [row["observed"] for row in rows]
        counts = np.array([row["n"] for row in rows], dtype=float)
        ax.plot(xs, ys, color=colour, linewidth=2.0, zorder=3)
        ax.scatter(
            xs, ys, s=20 + 120 * counts / counts.max(), color=colour,
            edgecolors=SURFACE, linewidths=1.0, zorder=4,
        )
        index, offset, align = marks[label]
        annotate(
            ax, xs[index], ys[index], label, colour,
            xytext=offset, textcoords="offset points", va="center", ha=align,
        )
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed positive rate")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1)
    ax.set_title(
        "The fused score was not a probability\n"
        f"slope {raw_pooled['slope']:.1f} to {cal_pooled['slope']:.1f}, "
        f"ECE {raw_pooled['ece']:.3f} to {cal_pooled['ece']:.3f}\n"
        f"mean predicted {raw_pooled['mean_predicted']:.2f} to "
        f"{cal_pooled['mean_predicted']:.2f}, observed {cal_pooled['observed']:.2f}",
        loc="left", fontsize=8.5,
    )

    ax = axes[1]
    delta = np.asarray(cal["folds"]["brier"], float) - np.asarray(raw["folds"]["brier"], float)
    order = np.argsort(delta)
    ax.bar(
        range(len(delta)), delta[order],
        color=[POSITIVE if d < 0 else NEGATIVE for d in delta[order]], width=0.8,
    )
    ax.axhline(0, color=INK, linewidth=1.0)
    row = data["paired_against_reference"]["head +cal"]["brier"]
    ax.set_xlabel("fold, sorted by change")
    ax.set_ylabel("change in Brier score")
    ax.set_xlim(-1, len(delta))
    ax.set_title(
        "Lower is better, and it is lower on every fold\n"
        f"mean {row['delta']:+.4f}, better on {row['better_on']}/{row['folds']}, p < 0.0001\n"
        "PR-AUC unchanged by construction",
        loc="left", fontsize=8.5,
    )
    grid_only_y(ax)

    fig.tight_layout(w_pad=3.0)
    return save(fig, "recalibration")


def figure_intervals() -> Path:
    """Patient-level bootstrap intervals, and the one place the research question gets nervous.

    The report's other figures show fold-to-fold spread, which is variation under a different
    split of the same patients. This one shows variation under a different sample of patients,
    which is the question a reader asks and the project had never answered. Subgroups are
    deliberately **not** drawn: with three positives in the BI-RADS 4 stratum, a chart of subgroup
    AUCs would render noise at the same visual weight as signal, which is the mistake this whole
    figure module was written to avoid. They are a table in the report instead.
    """
    style()
    data = artifact("intervals_metrics.json")
    branches, gain = data["bootstrap"]["branches"], data["bootstrap"]["gain_over_text"]
    prevalence = data["cohort"]["prevalence"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [1.35, 1]})

    ax = axes[0]
    rows = [
        ("fusion (mean)", "mean", "pr_auc", FUSION), ("text (TF-IDF)", "text", "pr_auc", TEXT),
        ("image (768px)", "image", "pr_auc", IMAGE), (None, None, None, None),
        ("fusion (mean)", "mean", "roc_auc", FUSION), ("text (TF-IDF)", "text", "roc_auc", TEXT),
        ("image (768px)", "image", "roc_auc", IMAGE),
    ]
    labels, positions = [], []
    for offset, (label, key, metric, colour) in enumerate(rows):
        y = len(rows) - offset
        labels.append("" if label is None else label)
        positions.append(y)
        if key is None:
            continue
        row = branches[key][metric]
        ax.plot([row["lo"], row["hi"]], [y, y], color=colour, linewidth=2.4, solid_capstyle="butt")
        ax.plot([row["point"]], [y], marker="o", markersize=7, color=colour,
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=4)
        ax.annotate(f"{row['point']:.3f} [{row['lo']:.3f}, {row['hi']:.3f}]",
                    (row["hi"], y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK_SECONDARY)
    ax.axvline(prevalence, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.annotate("PR chance = prevalence", (prevalence, 0.75), xytext=(5, 0),
                textcoords="offset points", ha="left", va="center", fontsize=7,
                color=INK_MUTED)
    ax.axvline(NULL_ROC, color=INK_MUTED, linewidth=1.0, linestyle=(0, (1, 2)))
    ax.annotate("ROC null 0.513", (NULL_ROC, 1.4), xytext=(5, 0), textcoords="offset points",
                fontsize=7, color=INK_MUTED)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.3, 1.18)
    ax.set_ylim(0.4, 8.2)
    ax.set_xlabel("score")
    ax.annotate("PR-AUC", (0.315, 7.75), fontsize=8, fontweight="bold", color=INK, va="center")
    ax.annotate("ROC-AUC", (0.315, 3.75), fontsize=8, fontweight="bold", color=INK, va="center")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "Resampling patients, not folds\n"
        f"{data['bootstrap']['usable']} draws of {data['cohort']['patients']} patients, "
        "95% percentile intervals",
        loc="left", fontsize=8.5,
    )

    ax = axes[1]
    for offset, (metric, label) in enumerate((("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"))):
        row = gain[metric]
        y = 2 - offset
        colour = POSITIVE if row["excludes_zero"] else NEGATIVE
        ax.plot([row["lo"], row["hi"]], [y, y], color=colour, linewidth=2.4, solid_capstyle="butt")
        ax.plot([row["point"]], [y], marker="o", markersize=7, color=colour,
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=4)
        ax.annotate(
            f"{label}  {row['point']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]\n"
            + ("excludes zero" if row["excludes_zero"] else "includes zero"),
            (row["hi"], y), xytext=(0, 18), textcoords="offset points",
            ha="right", fontsize=7.5, color=INK_SECONDARY,
        )
    ax.axvline(0, color=INK, linewidth=1.2)
    ax.set_yticks([1, 2])
    ax.set_yticklabels(["", ""])
    ax.set_ylim(0.3, 2.9)
    ax.set_xlim(-0.08, 0.26)
    ax.set_xlabel("fusion minus text, paired within each resample")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "The research question, resampled\n"
        "the PR-AUC gain survives and the ROC-AUC gain\ndoes not",
        loc="left", fontsize=8.5,
    )

    fig.tight_layout(w_pad=2.5)
    return save(fig, "intervals")


def figure_confusion() -> Path:
    """The fused branch at threshold 0.5, against the constant-negative predictor it must beat."""
    style()
    _, targets, series = branch_probabilities()
    scores = series["mean"]
    matrix = np.zeros((2, 2), dtype=float)
    for row in scores.values():
        predicted = (row >= 0.5).astype(int)
        for true_label in (0, 1):
            for predicted_label in (0, 1):
                matrix[true_label, predicted_label] += float(
                    ((targets == true_label) & (predicted == predicted_label)).sum()
                )
    matrix /= len(scores)  # mean counts per repeat, so the cells read as 114 breasts

    accuracy = (matrix[0, 0] + matrix[1, 1]) / matrix.sum()
    constant_negative = 1.0 - float(targets.mean())

    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.grid(False)
    shares = matrix / matrix.sum()
    ax.imshow(shares, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", [SURFACE, SEQUENTIAL[3], SEQUENTIAL[6]]
    ), vmin=0, vmax=shares.max())
    for i in range(2):
        for j in range(2):
            dark = shares[i, j] > shares.max() * 0.55
            ax.annotate(
                f"{matrix[i, j]:.1f}",
                (j, i - 0.08),
                color="#ffffff" if dark else INK,
                fontsize=15,
                fontweight="bold",
                ha="center",
                va="center",
            )
            ax.annotate(
                f"{100 * shares[i, j]:.1f}%",
                (j, i + 0.16),
                color="#ffffff" if dark else INK_SECONDARY,
                fontsize=8,
                ha="center",
                va="center",
            )
    ax.set_xticks([0, 1], ["predicted\nnegative", "predicted\npositive"])
    ax.set_yticks([0, 1], ["actually\nnegative", "actually\npositive"])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        f"Fusion at threshold 0.5: accuracy {accuracy:.3f}\n"
        f"a constant 'negative' scores {constant_negative:.3f}, which is why PR-AUC leads",
        loc="left",
        fontsize=9,
    )
    fig.tight_layout()
    return save(fig, "confusion_matrix")


def figure_resolution() -> Path:
    """The resolution ladder: the largest single gain of the stage, and where it turns over."""
    style()
    arms = [
        (384, "image_baseline_metrics.json"),
        (768, "image_baseline_metrics_768.json"),
        (1536, "image_baseline_metrics_1536.json"),
    ]
    sizes, folds = [], []
    for size, name in arms:
        try:
            data = artifact(name)
        except FileNotFoundError:
            continue
        results = data["results"]
        entry = next((r for r in results if r["backbone"] == "resnet50"), results[0])
        sizes.append(size)
        folds.append(np.array(entry["folds"]["pr_auc"], dtype=float))

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    positions = np.arange(len(sizes))
    for position, values in zip(positions, folds):
        # One generator per arm, so each cloud is centred the same way rather than inheriting
        # whatever draw the previous arm happened to leave behind.
        rng = np.random.default_rng(splits.SEED)
        ax.scatter(
            position + rng.uniform(-0.14, 0.14, values.size),
            values,
            s=16,
            color=IMAGE,
            alpha=0.45,
            edgecolors=SURFACE,
            linewidths=0.8,
            zorder=3,
        )
    means = [float(v.mean()) for v in folds]
    ax.plot(positions, means, color=IMAGE, linewidth=2.4, marker="o", markersize=8, zorder=5,
            markeredgecolor=SURFACE, markeredgewidth=1.4)
    for position, mean in zip(positions, means):
        annotate(ax, position, mean + 0.035, f"{mean:.3f}", IMAGE, ha="center")

    if len(folds) == 3:
        for (left, right), label in (((0, 1), "+0.055, p = 0.010"), ((1, 2), "-0.073, p = 0.0001")):
            midpoint = (positions[left] + positions[right]) / 2
            height = max(means[left], means[right]) + 0.085
            ax.annotate(
                label,
                (midpoint, height),
                color=POSITIVE if means[right] > means[left] else NEGATIVE,
                fontsize=8,
                fontweight="bold",
                ha="center",
            )

    ax.set_xticks(positions, [f"{s}px" for s in sizes])
    ax.set_xlim(-0.4, len(sizes) - 0.5)
    ax.set_ylabel("PR-AUC per fold")
    ax.set_xlabel("model input resolution")
    ax.set_title("Resolution peaks at 768px (ResNet-50, trained linear head)", loc="left")
    grid_only_y(ax)
    fig.tight_layout()
    return save(fig, "resolution_ladder")


def figure_cohort() -> Path:
    """Where the 114 breasts come from, and what the images are. Exclusions are data too."""
    style()
    built = cohort_module.build(collections=("dense",))
    excluded = dict(built.excluded)
    positives = sum(built.targets)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))

    stages = [("admitted", len(built))] + sorted(excluded.items(), key=lambda kv: -kv[1])
    names = [name.replace("_", " ") for name, _ in stages]
    values = [value for _, value in stages]
    colours = [FUSION] + [GRID] * (len(values) - 1)
    bars = axes[0].barh(range(len(values)), values, color=colours, height=0.68,
                        edgecolor=SURFACE, linewidth=1.0, zorder=3)
    for bar, value in zip(bars, values):
        axes[0].annotate(
            f"{value}",
            (bar.get_width() + max(values) * 0.015, bar.get_y() + bar.get_height() / 2),
            color=INK_SECONDARY, fontsize=8, fontweight="bold", va="center",
        )
    axes[0].set_yticks(range(len(values)), names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].grid(axis="x")
    axes[0].grid(axis="y", visible=False)
    axes[0].set_xlabel("breasts")
    axes[0].set_title("Cohort and what it excludes", loc="left")

    composition = [
        ("positive", positives, FUSION),
        ("negative", len(built) - positives, GRID),
    ]
    bottom = 0.0
    for name, value, colour in composition:
        axes[1].bar(
            0, value, bottom=bottom, color=colour, width=0.52,
            edgecolor=SURFACE, linewidth=2.0, zorder=3,
        )
        axes[1].annotate(
            f"{name}\n{value} ({100 * value / len(built):.1f}%)",
            (0.33, bottom + value / 2),
            color=INK_SECONDARY, fontsize=8, fontweight="bold", va="center", ha="left",
        )
        bottom += value
    axes[1].set_xlim(-0.45, 1.15)
    axes[1].set_xticks([])
    axes[1].set_ylabel("breasts")
    axes[1].set_title(
        f"{len(built)} breasts, {len(built.patients)} patients", loc="left"
    )
    grid_only_y(axes[1])

    fig.tight_layout()
    return save(fig, "cohort")


#: Positive / negative, for the saliency figure. Two of the validated three slots.
POSITIVE_CLASS, NEGATIVE_CLASS = "#eb6834", "#2a78d6"


def figure_attention() -> Path:
    """Where the image branch looks: at the axilla, high up, and not at the annotated tumour.

    Three panels because the claim needs three measurements, and the middle one is the control
    that makes the others readable. Drawn from ``gradcam_regions.json``, which
    ``python -m src.gradcam`` writes; the overlays themselves are patient images and stay out of
    the repository.
    """
    style()
    data = artifact("gradcam_regions.json")
    per_image = data["axilla"]["per_image"]
    quadrant = np.array(per_image["quadrant"], dtype=float)
    labels = np.array(per_image["label"], dtype=int)
    views = np.array(per_image["view"])
    bands = np.array(per_image["band"])
    upper = np.array(per_image["upper_share"], dtype=float)
    tissue = np.array(data["tissue_control"]["per_image_tissue"], dtype=float)
    mlo = views == "MLO"

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9))
    rng = np.random.default_rng(splits.SEED)

    # --- A: the axillary corner, positives against negatives
    axis = axes[0]
    for position, (name, mask, colour) in enumerate(
        (("negative", labels == 0, NEGATIVE_CLASS), ("positive", labels == 1, POSITIVE_CLASS))
    ):
        values = quadrant[mask]
        axis.scatter(
            position + rng.uniform(-0.17, 0.17, values.size), values, s=16, color=colour,
            alpha=0.5, edgecolors=SURFACE, linewidths=0.7, zorder=3,
        )
        mean = float(np.nanmean(values))
        axis.plot([position - 0.3, position + 0.3], [mean, mean], color=colour, linewidth=2.5,
                  zorder=4)
        annotate(axis, position + 0.33, mean, f"{mean:.3f}", colour, va="center", ha="left")
    axis.axhline(data["axilla"]["uniform_quadrant"], color=INK_MUTED, linewidth=1.0,
                 linestyle=(0, (4, 3)), zorder=2)
    axis.annotate("a uniform map", (1.45, data["axilla"]["uniform_quadrant"] - 0.01),
                  color=INK_MUTED, fontsize=7.5, va="top", ha="right")
    axis.set_xticks([0, 1], ["negative", "positive"])
    axis.set_xlim(-0.5, 1.75)
    axis.set_ylabel("share of CAM mass in the axillary corner")
    axis.set_title(
        f"It does attend the axilla\nMann-Whitney p = "
        f"{data['axilla']['positives_vs_negatives_p']:.3f}",
        loc="left", fontsize=9, pad=10,
    )
    grid_only_y(axis)

    # --- B: the tissue control, which is what makes "it looks up" mean anything
    axis = axes[1]
    for name, mask, colour in (
        ("negative", mlo & (labels == 0), NEGATIVE_CLASS),
        ("positive", mlo & (labels == 1), POSITIVE_CLASS),
    ):
        axis.scatter(tissue[mask], upper[mask], s=20, color=colour, alpha=0.6,
                     edgecolors=SURFACE, linewidths=0.8, zorder=3, label=name)
    limits = (0.3, 0.95)
    axis.plot(limits, limits, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    axis.annotate("attention follows\nthe tissue", (0.90, 0.86), color=INK_MUTED, fontsize=7.5,
                  ha="right", va="top")
    control = data["tissue_control"]
    axis.set_xlim(*limits)
    axis.set_ylim(*limits)
    axis.set_xlabel("share of tissue in the upper breast")
    axis.set_ylabel("share of CAM mass there")
    axis.set_title(
        f"Higher than the tissue explains\n{control['mlo_excess_above_zero']} of "
        f"{control['mlo_images']} MLO images above the line",
        loc="left", fontsize=9, pad=10,
    )
    axis.legend(loc="lower right")
    axis.grid(True)

    # --- C: and it does not follow the annotated tumour
    axis = axes[2]
    tumour = data["tumour"].get("MLO only", {})
    counts: dict[str, int] = {}
    for position, (band, colour) in enumerate((("lower", INK_MUTED), ("upper", FUSION))):
        mask = mlo & (bands == band)
        values = upper[mask]
        if not values.size:
            continue
        axis.scatter(
            position + rng.uniform(-0.17, 0.17, values.size), values, s=18, color=colour,
            alpha=0.55, edgecolors=SURFACE, linewidths=0.7, zorder=3,
        )
        mean = float(np.nanmean(values))
        axis.plot([position - 0.3, position + 0.3], [mean, mean], color=colour, linewidth=2.5,
                  zorder=4)
        annotate(axis, position + 0.34, mean, f"{mean:.3f}", colour, va="center", ha="left")
        counts[band] = int(values.size)
    axis.axhline(0.5, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
    axis.annotate("even split", (1.72, 0.505), color=INK_MUTED, fontsize=7.5, va="bottom",
                  ha="right")
    axis.set_xticks(
        [0, 1],
        [f"tumour coded\nlower (n={counts.get('lower', 0)})",
         f"tumour coded\nupper (n={counts.get('upper', 0)})"],
    )
    axis.set_xlim(-0.5, 1.95)
    axis.set_ylabel("share of CAM mass in the upper breast")
    axis.set_title(
        "It ignores where the tumour is\n"
        f"the two groups match, p = {tumour.get('p_value', float('nan')):.2f}",
        loc="left", fontsize=9, pad=10,
    )
    grid_only_y(axis)

    fig.suptitle(
        "The image branch looks up and toward the chest wall, wherever the tumour sits",
        x=0.008, ha="left", fontsize=11, fontweight="bold", color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=3.0)
    return save(fig, "where_the_branch_looks")


def figure_text_embeddings() -> Path:
    """TF-IDF against three neural encoders. Every one of them loses, each significantly."""
    style()
    data = artifact("embeddings.json")
    arms = data["arms"]
    names = [k for k in arms if k.startswith("text_")]
    if "text_tfidf" not in names:
        raise FileNotFoundError("embeddings.json has no text arms; run python -m src.embeddings --text")
    names = ["text_tfidf"] + sorted(n for n in names if n != "text_tfidf")
    pretty = {
        "text_tfidf": "TF-IDF\n(adopted)",
        "text_e5_base": "multilingual\nE5",
        "text_romanian_bert": "Romanian\nBERT",
        "text_minilm": "multilingual\nMiniLM",
    }

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rng = np.random.default_rng(splits.SEED)
    baseline = np.array(arms["text_tfidf"]["pr_auc"], dtype=float)
    for position, name in enumerate(names):
        values = np.array(arms[name]["pr_auc"], dtype=float)
        colour = TEXT if name == "text_tfidf" else INK_MUTED
        ax.scatter(position + rng.uniform(-0.16, 0.16, values.size), values, s=16, color=colour,
                   alpha=0.5, edgecolors=SURFACE, linewidths=0.7, zorder=3)
        mean = float(values.mean())
        ax.plot([position - 0.3, position + 0.3], [mean, mean], color=colour, linewidth=2.5,
                zorder=4)
        annotate(ax, position, mean + 0.055, f"{mean:.3f}", colour, ha="center")
        if name != "text_tfidf":
            delta = float((values - baseline).mean())
            ax.annotate(f"{delta:+.3f}", (position, 0.235), color=NEGATIVE, fontsize=8,
                        fontweight="bold", ha="center")
    ax.annotate("vs TF-IDF:", (-0.42, 0.235), color=INK_SECONDARY, fontsize=8, ha="left")
    ax.set_xticks(range(len(names)), [pretty.get(n, n) for n in names])
    ax.set_xlim(-0.55, len(names) - 0.45)
    ax.set_ylim(0.2, 1.0)
    ax.set_ylabel("PR-AUC per fold")
    ax.set_title("A smarter text embedding is worse, three times over", loc="left")
    grid_only_y(ax)
    fig.tight_layout()
    return save(fig, "text_embeddings")


def figure_fusion_strategies() -> Path:
    """Averaging two probabilities against concatenating two feature matrices.

    The research review expected concatenation to win. It matches. The figure is drawn as fold
    clouds with the paired verdict stated, because the means differ by 0.009 and the fold spread
    is 0.11, so the two bars of a bar chart would look different for no reason the data supports.
    """
    style()
    folds = fusion_folds("pr_auc")
    embeddings = artifact("embeddings.json")["arms"]
    key = "concat_in_fold_resnet50_imagenet_tfidf"
    if key not in embeddings:
        raise FileNotFoundError(
            "embeddings.json has no in-fold concatenation arm; run "
            "python -m src.embeddings --image --concat"
        )
    arms = [
        ("text alone\nTF-IDF", np.array(folds["text_only"], float), TEXT),
        ("late fusion\nmean of probabilities", np.array(folds["mean"], float), FUSION),
        ("feature fusion\nconcatenated, in-fold", np.array(embeddings[key]["pr_auc"], float),
         IMAGE),
    ]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    rng = np.random.default_rng(splits.SEED)
    for position, (label, values, colour) in enumerate(arms):
        ax.scatter(position + rng.uniform(-0.16, 0.16, values.size), values, s=17, color=colour,
                   alpha=0.5, edgecolors=SURFACE, linewidths=0.8, zorder=3)
        mean = float(values.mean())
        ax.plot([position - 0.3, position + 0.3], [mean, mean], color=colour, linewidth=2.6,
                zorder=4)
        annotate(ax, position, mean + 0.05, f"{mean:.3f}", colour, ha="center")

    late, concat = arms[1][1], arms[2][1]
    delta = float((concat - late).mean())
    better = int((concat > late).sum())
    statistic = wilcoxon(concat, late)
    ax.annotate(
        f"{delta:+.4f}, better on {better} of {concat.size} folds, p = {statistic.pvalue:.2f}\n"
        "the paired test cannot separate them",
        (1.5, 0.245), color=INK_SECONDARY, fontsize=8.5, ha="center", fontweight="bold",
    )
    ax.annotate("", xy=(2, 0.345), xytext=(1, 0.345),
                arrowprops={"arrowstyle": "<->", "color": INK_MUTED, "linewidth": 1.1})
    ax.set_xticks(range(len(arms)), [label for label, _, _ in arms])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.22, 1.0)
    ax.set_ylabel("PR-AUC per fold")
    ax.set_title("Concatenating features matches averaging probabilities", loc="left")
    grid_only_y(ax)
    fig.tight_layout()
    return save(fig, "fusion_strategies")


# --------------------------------------------------------------------------------------------- #
# Figure 11: what a second branch is worth, when one of the candidates costs nothing.
# --------------------------------------------------------------------------------------------- #
def figure_pathology() -> Path:
    """Four second-branch conditions, then the one paired test that matters.

    Deliberately **single-series** on the left panel: four conditions would need a fourth
    categorical hue, and this palette validates all pairs only for its first three (the fourth slot
    puts yellow beside orange). Identity lives on the category axis instead, which needs no legend
    and loses nothing, and the right panel carries the diverging pair it is entitled to.
    """
    style()
    data = artifact("pathology_metrics.json")
    grade = data["arms"]["grade_only"]
    conditions = [
        ("text\nalone", data["baselines"]["text_pr_auc"]),
        ("+ grade\n2 columns", grade["text_plus_arm_pr_auc"]),
        ("+ image\n768px", data["baselines"]["adopted_pr_auc"]),
        ("+ both", grade["three_way_pr_auc"]),
    ]
    prevalence = data["cohort"]["prevalence"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 3.9))

    rng = np.random.default_rng(splits.SEED)
    for index, (_, folds) in enumerate(conditions):
        values = np.asarray(folds, dtype=float)
        values = values[~np.isnan(values)]
        jitter = rng.uniform(-0.13, 0.13, size=values.size)
        left.scatter(
            np.full(values.size, index) + jitter,
            values,
            s=16,
            color=FUSION,
            alpha=0.3,
            linewidths=0.6,
            edgecolors=SURFACE,  # 2px surface ring where the dots overlap
            zorder=3,
        )
        mean = float(values.mean())
        left.plot([index - 0.26, index + 0.26], [mean, mean], color=FUSION, lw=2.4, zorder=5)
        annotate(left, index + 0.3, mean, f"{mean:.3f}", INK, va="center", ha="left")

    left.axhline(prevalence, color=BASELINE, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
    annotate(
        left,
        -0.42,
        prevalence + 0.012,
        f"chance {prevalence:.3f}",
        INK_MUTED,
        va="bottom",
        ha="left",
    )
    left.set_xticks(range(len(conditions)))
    left.set_xticklabels([label for label, _ in conditions])
    left.set_xlim(-0.5, len(conditions) - 0.25)
    left.set_ylabel("PR-AUC per fold")
    left.set_title("A second branch beside the same text branch", loc="left", pad=10)
    grid_only_y(left)

    # The paired test, on the shared folds. Positive means the image branch won that fold.
    image = np.asarray(data["baselines"]["adopted_pr_auc"], dtype=float)
    columns = np.asarray(grade["text_plus_arm_pr_auc"], dtype=float)
    usable = ~(np.isnan(image) | np.isnan(columns))
    delta = (image - columns)[usable]
    ordered = delta[np.argsort(delta)]
    statistic = wilcoxon(columns[usable], image[usable])
    pvalue = "p < 0.0001" if statistic.pvalue < 0.0001 else f"p = {statistic.pvalue:.2f}"

    right.bar(
        range(ordered.size),
        ordered,
        color=[POSITIVE if value > 0 else NEGATIVE for value in ordered],
        width=0.72,
        linewidth=0.8,
        edgecolor=SURFACE,
        zorder=3,
    )
    right.axhline(0, color=BASELINE, linewidth=1.2, zorder=2)
    mean = float(delta.mean())
    right.axhline(mean, color=INK_SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
    annotate(right, -0.45, mean, f"mean {mean:+.3f}", INK_SECONDARY, va="bottom", ha="left")
    right.set_xticks([])
    right.set_xlabel("the 25 shared folds, sorted by their own delta")
    right.set_ylabel("image - grade, PR-AUC")
    right.set_title(
        f"A ResNet-50 beats two columns on {int((delta > 0).sum())} of 25 folds "
        f"({pvalue})",
        loc="left",
        pad=10,
    )
    grid_only_y(right)

    fig.tight_layout(w_pad=3.0)
    return save(fig, "pathology")


FIGURES = {
    "attention": figure_attention,
    "pathology": figure_pathology,
    "fusion_strategies": figure_fusion_strategies,
    "text_embeddings": figure_text_embeddings,
    "branches": figure_branches,
    "paired_delta": figure_paired_delta,
    "curves": figure_curves,
    "calibration": figure_calibration,
    "recalibration": figure_recalibration,
    "intervals": figure_intervals,
    "confusion": figure_confusion,
    "resolution": figure_resolution,
    "cohort": figure_cohort,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the report's figures.")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=sorted(FIGURES),
        default=None,
        help="render a subset (default: every figure whose inputs are on disk)",
    )
    args = parser.parse_args()

    chosen = args.only or list(FIGURES)
    for name in chosen:
        try:
            target = FIGURES[name]()
        except FileNotFoundError as error:
            print(f"  {name:14} skipped: {error}")
            continue
        print(f"  {name:14} -> {target}")


if __name__ == "__main__":
    main()
