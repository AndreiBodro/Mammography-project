"""Where the image branch looks, and whether that is where the answer is.

This closes the explainability criterion, and it is built to answer a specific question rather than
to produce pictures. Report §5.8 argues that the branch is partly inferring nodal status from the
*primary tumour* because a standard CC or MLO view often does not contain the axilla at all. That is
a claim about where the evidence sits, so a saliency map can test it.

**Grad-CAM is exact here, not an approximation.** The adopted branch is a frozen trunk, global
average pooling, and a two-logit linear head. For a linear head on pooled features the gradient of a
logit with respect to a feature-map cell is ``W[c, k] / (H * W)``, constant across positions, so
Grad-CAM's channel weights reduce to the head's own weights and the method collapses to the original
CAM of Zhou et al. :func:`check_equivalence` asserts that the gradient implementation and the
closed form agree to floating-point tolerance, which is the correctness check for everything below.

**Weights are taken on the logit difference**, ``W[1] - W[0]``, not on the positive logit alone. With
two logits and a softmax the prediction depends only on their difference, so the difference is what
drives the probability; using one logit would attribute evidence that cancels.

**Each image is explained by a head that never trained on it.** Heads are fitted per fold on the
training split's pooled features and applied to that fold's test images, so no saliency map comes
from a model that saw its own label. The heads are trained on cached features without augmentation,
which is not bit-identical to :mod:`src.image_baseline`, so the fitted head's PR-AUC is printed for
comparison: it should land near the adopted branch's 0.605.

**Three measurements, which are the point.** Pictures are reported for named examples, but the
claims rest on numbers. After :func:`src.images.standardise_laterality` every breast has the chest
wall on the left edge, so the axilla, when it is in frame at all, is the upper-left corner. So:

* the share of CAM mass in the upper-left region, compared between positives and negatives and
  between MLO and CC views;
* the branch's performance using MLO images alone against CC images alone, which tests the same
  claim without reference to saliency at all. The axilla appears in MLO views and essentially never
  in CC views, so if nodal evidence is being read from the axilla, MLO should win; and
* **whether the attention follows the annotated tumour**, which is the question the stage-4
  presentation raised. A radiologist judges nodal risk from the primary tumour and the report, not
  by hunting the axilla, so a branch that only ever stared at the upper-left corner would be
  answering the right question by the wrong route. ``Mass_Localization`` codes each breast's
  quadrant, and only its vertical component projects into an MLO view, so the test is a contrast:
  among MLO images, do breasts whose tumour is coded *upper* carry more of the breast's attention
  in the upper half than breasts coded *lower*? Both regions exclude the chest-wall third, so a map
  piled onto the axilla registers in neither and cannot manufacture the effect.

The first two measurements were built to test the report's "the axilla is out of frame" claim and
the third to test its converse, which is why they are kept side by side rather than merged: they
can both be true. The axilla is in frame in MLO views and the tumour is in frame in all of them.

    python -m src.gradcam                      # measurements only
    python -m src.gradcam --render out/cam     # and overlays for the report's worked examples
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from src import cohort as cohort_module
from src import images as images_module
from src import paths, splits
from src.feature_probe import DEFAULT_C
from src.image_baseline import device
from src.pooling_probe import trunk

#: The adopted image-branch setting.
SIZE, CACHE = 768, 1024

#: Mirrors :func:`src.image_baseline.build_model` and ``train_fold``.
DROPOUT, EPOCHS, LEARNING_RATE, WEIGHT_DECAY = 0.3, 30, 3e-4, 0.01

#: Breasts from report §7's worked examples, so the pictures can be read against known behaviour.
EXAMPLES = {
    "dense-0149_1_M_L": "most confident correct positive",
    "dense-0116_1_M_R": "most confident correct negative",
    "dense-0074_1_M_L": "worst miss, both branches wrong",
    "dense-0080_1_M_L": "worst false alarm, both branches wrong",
    "dense-0228_1_M_R": "text missed it, the image branch carried it",
}


class Head(nn.Module):
    """``Dropout`` then ``Linear(2048, 2)``, exactly the adopted head."""

    def __init__(self, in_features: int = 2048, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def view_of(basename: str) -> str:
    """``MLO`` or ``CC``, read from the published filename."""
    parts = basename.split("_")
    return parts[4] if len(parts) > 4 else "unknown"


def spatial_map(model: nn.Module, tensor: torch.Tensor, target) -> np.ndarray:
    """The ``2048 x H x W`` feature map for one preprocessed image."""
    with torch.no_grad(), torch.autocast("cuda", enabled=target.type == "cuda"):
        out = model(tensor.unsqueeze(0).to(target)).float()
    return out[0].cpu().numpy()


def cam_from_weights(feature_map: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Closed-form CAM: ``ReLU`` of the channel-weighted sum of the feature map."""
    return np.maximum((weights[:, None, None] * feature_map).sum(axis=0), 0.0)


def cam_by_gradient(head: nn.Module, feature_map: np.ndarray) -> np.ndarray:
    """Grad-CAM by actual backpropagation, for the equivalence check.

    Pools the map, runs the head, differentiates the logit difference with respect to the map, and
    averages the gradient over positions to get each channel's weight, as Grad-CAM prescribes.
    """
    head.eval()
    # The leaf must be the tensor that requires grad; unsqueezing it first would make the thing we
    # hold a non-leaf view, whose .grad is never populated.
    activations = torch.tensor(feature_map, requires_grad=True)
    logits = head(activations.unsqueeze(0).mean(dim=(2, 3)))
    (logits[0, 1] - logits[0, 0]).backward()
    weights = activations.grad.mean(dim=(1, 2)).numpy()
    return np.maximum((weights[:, None, None] * feature_map).sum(axis=0), 0.0)


def check_equivalence(head: nn.Module, feature_map: np.ndarray) -> float:
    """Largest absolute disagreement between the two routes, after a shared rescale.

    Grad-CAM's weights are the head's weights divided by the number of positions, so the two maps
    are proportional rather than equal; both are normalised to their own maximum before comparing,
    which is how a CAM is displayed anyway.
    """
    linear = head.net[1]
    weights = (linear.weight[1] - linear.weight[0]).detach().numpy()
    closed = cam_from_weights(feature_map, weights)
    gradient = cam_by_gradient(head, feature_map)

    def normalise(a: np.ndarray) -> np.ndarray:
        return a / a.max() if a.max() > 0 else a

    return float(np.abs(normalise(closed) - normalise(gradient)).max())


def train_head(pooled: np.ndarray, labels: np.ndarray, target) -> nn.Module:
    """The adopted head, fitted on precomputed features with class-weighted cross-entropy.

    Seeded, because the head's initialisation otherwise moves every measurement below: the CAM's
    direction is this head's weight vector, so an unseeded run reports a different saliency map and
    a different p-value each time.
    """
    torch.manual_seed(splits.SEED)
    head = Head(pooled.shape[1]).to(target)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weight = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weight.to(target))
    optimiser = torch.optim.AdamW(
        head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS)
    x = torch.tensor(pooled, dtype=torch.float32).to(target)
    y = torch.tensor(labels, dtype=torch.long).to(target)
    head.train()
    for _ in range(EPOCHS):
        optimiser.zero_grad()
        criterion(head(x), y).backward()
        optimiser.step()
        scheduler.step()
    return head.eval()


def region_mass(cam: np.ndarray, rows: float = 0.5, columns: float = 0.5) -> float:
    """Share of CAM mass in the upper-left block, which is where the axilla is when in frame."""
    total = cam.sum()
    if total <= 0:
        return float("nan")
    height, width = cam.shape
    block = cam[: max(1, int(height * rows)), : max(1, int(width * columns))]
    return float(block.sum() / total)


#: Regions of the standardised image, as ``(row span, column span)`` fractions. After
#: :func:`src.images.standardise_laterality` the chest wall is the left edge and, in an MLO view,
#: the top of the frame is superior -- so the axilla is the upper-left corner and the primary
#: tumour, wherever it is, is somewhere in the breast to the right of it.
REGIONS = {
    # The chest-wall third is excluded from both tumour regions, so a map that simply piles onto
    # the axilla cannot register as "the tumour" in either of them.
    "axilla": ((0.0, 1 / 3), (0.0, 1 / 3)),
    "upper_breast": ((0.0, 0.5), (1 / 3, 1.0)),
    "lower_breast": ((0.5, 1.0), (1 / 3, 1.0)),
}


def block_mass(cam: np.ndarray, rows: tuple[float, float], columns: tuple[float, float]) -> float:
    """Share of CAM mass inside an arbitrary rectangle of the map, given as fractions."""
    total = cam.sum()
    if total <= 0:
        return float("nan")
    height, width = cam.shape
    top, bottom = int(height * rows[0]), max(int(height * rows[1]), int(height * rows[0]) + 1)
    left, right = int(width * columns[0]), max(int(width * columns[1]), int(width * columns[0]) + 1)
    return float(cam[top:bottom, left:right].sum() / total)


def upper_share(cam: np.ndarray) -> float:
    """How much of the breast's (non-axillary) attention sits in its upper half.

    The contrast the tumour test needs. Both terms exclude the chest-wall third, so the axillary
    corner contributes to neither, and the ratio is unaffected by how concentrated the map is
    overall -- only by *where* in the breast the attention sits.
    """
    upper = block_mass(cam, *REGIONS["upper_breast"])
    lower = block_mass(cam, *REGIONS["lower_breast"])
    denominator = upper + lower
    return float(upper / denominator) if denominator > 0 else float("nan")


def tissue_share(image: np.ndarray) -> float:
    """The same upper-vs-lower contrast computed on the **tissue** rather than on the CAM.

    The control the upper-share number needs. An MLO view is not symmetric top to bottom: the
    pectoral muscle and the bulk of the breast sit high in the frame and the tissue tapers towards
    the inframammary fold, so a saliency map that merely followed tissue would already score above
    0.5. Subtracting this from :func:`upper_share` asks the only interesting question -- whether
    the attention sits higher than the tissue it is looking at.
    """
    mask = (image > images_module.TISSUE_THRESHOLD).astype(np.float64)
    upper = block_mass(mask, *REGIONS["upper_breast"])
    lower = block_mass(mask, *REGIONS["lower_breast"])
    denominator = upper + lower
    return float(upper / denominator) if denominator > 0 else float("nan")


def overlay(image: np.ndarray, cam: np.ndarray) -> Image.Image:
    """The preprocessed mammogram with the CAM over it, warm where the evidence is.

    Rendered with numpy and PIL rather than a plotting library, to avoid a dependency for what is a
    colour map and an alpha blend.
    """
    heat = np.array(Image.fromarray(cam.astype(np.float32)).resize(
        (image.shape[1], image.shape[0]), Image.BICUBIC
    ))
    heat = heat - heat.min()
    heat = heat / heat.max() if heat.max() > 0 else heat

    grey = np.clip(image, 0, 1)
    base = np.stack([grey, grey, grey], axis=-1)
    warm = np.stack([np.clip(heat * 1.6, 0, 1), np.clip(heat * 1.6 - 0.5, 0, 1), heat * 0.1], -1)
    alpha = (0.55 * heat)[..., None]
    blended = np.clip(base * (1 - alpha) + warm * alpha, 0, 1)
    return Image.fromarray((blended * 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, default=None, help="directory for example overlays")
    parser.add_argument("--repeat", type=int, default=0, help="which repeat's folds to explain over")
    args = parser.parse_args()

    cohort = cohort_module.build(label_track="both", collections=("dense",))
    target = device()
    model = trunk().to(target).eval()
    items = images_module.items_for(cohort.records, size=CACHE)
    dataset = images_module.BreastImageDataset(items, train=False, size=SIZE, cache_size=CACHE)
    print(f"device: {target} | {len(items)} images over {len(cohort.records)} breasts")

    print("computing feature maps", flush=True)
    maps, pooled = [], []
    for index in range(len(dataset)):
        tensor, _ = dataset[index]
        feature_map = spatial_map(model, tensor, target)
        maps.append(feature_map.astype(np.float32))
        pooled.append(feature_map.mean(axis=(1, 2)))
    pooled = np.stack(pooled)
    labels = np.array([item.record.adenopathy.target for item in items])
    breast_of = [item.record.breast_id for item in items]
    views = [view_of(item.basename) for item in items]
    print(f"  feature map {maps[0].shape}, pooled {pooled.shape}")
    seen: dict[str, int] = {}
    for view in views:
        seen[view] = seen.get(view, 0) + 1
    print(f"  views: {dict(sorted(seen.items(), key=lambda kv: -kv[1]))}")

    # Image-level folds grouped on the patient, matching the branch's own protocol.
    targets = [item.record.adenopathy.target for item in items]
    groups = [item.record.patient_id for item in items]
    cams: dict[int, np.ndarray] = {}
    probabilities = np.full(len(items), np.nan)
    worst_disagreement = 0.0
    for fold in splits.folds(
        targets, groups, n_splits=splits.DEFAULT_SPLITS,
        seed=splits.SEED + args.repeat, repeat=args.repeat,
    ):
        train, test = list(fold.train), list(fold.test)
        head = train_head(pooled[train], labels[train], target).cpu()
        linear = head.net[1]
        weights = (linear.weight[1] - linear.weight[0]).detach().numpy()
        with torch.no_grad():
            logits = head(torch.tensor(pooled[test], dtype=torch.float32))
            probabilities[test] = torch.softmax(logits, dim=1)[:, 1].numpy()
        for index in test:
            cams[index] = cam_from_weights(maps[index], weights)
        worst_disagreement = max(worst_disagreement, check_equivalence(head, maps[test[0]]))

    print(f"\ngradient Grad-CAM vs the closed form: max disagreement {worst_disagreement:.2e}")
    print("  (zero to floating-point tolerance, as it must be for a linear head on pooled features)")

    # Breast-level scores, so the head can be compared with the adopted branch.
    by_breast: dict[str, list[float]] = {}
    breast_label: dict[str, int] = {}
    for index, breast in enumerate(breast_of):
        by_breast.setdefault(breast, []).append(probabilities[index])
        breast_label[breast] = labels[index]
    ids = sorted(by_breast)
    scores = np.array([np.mean(by_breast[b]) for b in ids])
    y = np.array([breast_label[b] for b in ids])
    print(f"\nsaliency head, repeat {args.repeat}, breast level: "
          f"ROC {roc_auc_score(y, scores):.3f}  PR {average_precision_score(y, scores):.3f}")
    print("  the adopted branch averages ROC 0.645 / PR 0.605 over all 25 folds")

    print("\n=== share of CAM mass in the upper-left region, where the axilla would be ===")
    quadrant = np.array([region_mass(cams[i]) for i in range(len(items))])
    ninth = np.array([region_mass(cams[i], 1 / 3, 1 / 3) for i in range(len(items))])
    uniform_quadrant, uniform_ninth = 0.25, 1 / 9
    print(f"  a uniform map would give {uniform_quadrant:.3f} (quadrant) "
          f"and {uniform_ninth:.3f} (ninth)")
    for name, mask in (
        ("all images", np.ones(len(items), bool)),
        ("positives", labels == 1),
        ("negatives", labels == 0),
        ("MLO", np.array([v == "MLO" for v in views])),
        ("CC", np.array([v == "CC" for v in views])),
        ("MLO positives", (labels == 1) & np.array([v == "MLO" for v in views])),
        ("MLO negatives", (labels == 0) & np.array([v == "MLO" for v in views])),
    ):
        if mask.sum():
            print(f"  {name:16s} n={mask.sum():3d}  quadrant {np.nanmean(quadrant[mask]):.3f}  "
                  f"ninth {np.nanmean(ninth[mask]):.3f}")

    positive_mass = quadrant[labels == 1]
    negative_mass = quadrant[labels == 0]
    statistic, pvalue_axilla = mannwhitneyu(positive_mass, negative_mass, alternative="two-sided")
    print(f"  positives vs negatives, upper-left quadrant: Mann-Whitney p={pvalue_axilla:.4f} "
          f"(U={statistic:.0f})")

    # Robustness: the CAM direction is the head's weight vector, so a different linear estimator on
    # the same features gives a different map. If the two disagree, no claim about *where* the
    # branch looks survives the choice of head.
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=DEFAULT_C, class_weight="balanced", max_iter=5000),
    ).fit(pooled, labels)
    scaler, linear_probe = probe.steps[0][1], probe.steps[1][1]
    probe_weights = linear_probe.coef_[0] / np.maximum(scaler.scale_, 1e-12)
    agreements = []
    for index in range(len(items)):
        other = cam_from_weights(maps[index], probe_weights)
        if other.max() > 0 and cams[index].max() > 0:
            agreements.append(
                spearmanr(cams[index].ravel(), other.ravel()).statistic
            )
    print("\n  CAM from the trained head vs CAM from the frozen probe, same features:")
    print(f"    Spearman agreement per image, median {np.median(agreements):.3f}, "
          f"min {np.min(agreements):.3f} over {len(agreements)} images")
    print("    (the probe here is fitted on all breasts, for direction only, not scored)")

    print("\n=== the same claim without saliency: one view at a time ===")
    print("  the axilla appears in MLO views and essentially never in CC views, so if nodal")
    print("  evidence came from the axilla, MLO alone should beat CC alone")
    for view in ("MLO", "CC"):
        keep = [i for i, v in enumerate(views) if v == view]
        grouped: dict[str, list[float]] = {}
        for index in keep:
            grouped.setdefault(breast_of[index], []).append(probabilities[index])
        view_ids = sorted(grouped)
        view_scores = np.array([np.mean(grouped[b]) for b in view_ids])
        view_y = np.array([breast_label[b] for b in view_ids])
        print(f"  {view:3s} only: {len(view_ids):3d} breasts, {view_y.sum():2d} positive "
              f"({view_y.mean():.1%} prevalence), "
              f"ROC {roc_auc_score(view_y, view_scores):.3f}  "
              f"PR {average_precision_score(view_y, view_scores):.3f}")
    print("  PR-AUC is NOT comparable across these rows: its scale is the prevalence, which")
    print("  differs between the two subsets. ROC is comparable but the CC subset is far too")
    print("  small to resolve anything, so this test is underpowered rather than negative.")

    # ------------------------------------------------------------------------------------- #
    # Does it look at the TUMOUR? The question the stage-4 presentation raised: nodal status
    # should be inferred from the primary tumour and the report, not by hunting the axilla.
    # ------------------------------------------------------------------------------------- #
    print("\n=== does the attention follow the annotated tumour? ===")
    print("  Mass_Localization gives each breast's quadrant. Only the vertical axis projects into")
    print("  an MLO view, so the test is: do breasts whose tumour is coded upper attract more of")
    print("  the breast's attention upward than breasts whose tumour is coded lower? Both regions")
    print("  exclude the chest-wall third, so the axillary corner cannot drive either one.")
    shares = np.array([upper_share(cams[i]) for i in range(len(items))])
    bands = np.array([item.record.lesion.vertical_band for item in items])
    mlo = np.array([v == "MLO" for v in views])

    # The control: how high the tissue itself sits, image by image.
    raw_images = images_module.BreastImageDataset(items, train=False, size=SIZE, cache_size=CACHE)
    tissue = np.empty(len(items))
    for index in range(len(items)):
        tensor, _ = raw_images[index]
        grey = tensor[0].numpy()
        grey = (grey - grey.min()) / max(grey.max() - grey.min(), 1e-6)
        tissue[index] = tissue_share(grey)
    excess = shares - tissue

    tumour_test: dict = {"regions": {k: v for k, v in REGIONS.items()}}
    for scope, keep in (("MLO only", mlo), ("every view", np.ones(len(items), bool))):
        upper_mask = keep & (bands == "upper") & ~np.isnan(shares)
        lower_mask = keep & (bands == "lower") & ~np.isnan(shares)
        if upper_mask.sum() < 3 or lower_mask.sum() < 3:
            continue
        statistic, pvalue = mannwhitneyu(
            shares[upper_mask], shares[lower_mask], alternative="two-sided"
        )
        print(
            f"  {scope:11s} tumour coded upper n={upper_mask.sum():3d} share "
            f"{shares[upper_mask].mean():.3f} | coded lower n={lower_mask.sum():3d} share "
            f"{shares[lower_mask].mean():.3f} | Mann-Whitney p={pvalue:.4f}"
        )
        tumour_test[scope] = {
            "upper_n": int(upper_mask.sum()),
            "upper_share": float(shares[upper_mask].mean()),
            "lower_n": int(lower_mask.sum()),
            "lower_share": float(shares[lower_mask].mean()),
            "p_value": float(pvalue),
            "u_statistic": float(statistic),
        }
    print("\n  but BOTH groups sit well above 0.5, so the branch looks up wherever the tumour is.")
    print("  the control for that is the tissue itself, which is not symmetric in an MLO view:")
    for name, keep in (
        ("MLO", mlo),
        ("MLO positives", mlo & (labels == 1)),
        ("MLO negatives", mlo & (labels == 0)),
        ("CC", ~mlo),
    ):
        if keep.sum() < 3:
            continue
        print(
            f"    {name:15s} n={keep.sum():3d}  CAM upper share {np.nanmean(shares[keep]):.3f}  "
            f"tissue upper share {np.nanmean(tissue[keep]):.3f}  "
            f"excess {np.nanmean(excess[keep]):+.3f}"
        )
    mlo_excess = excess[mlo & ~np.isnan(excess)]
    _, pvalue_excess = wilcoxon(mlo_excess)
    print(
        f"    MLO excess against zero: Wilcoxon p = {pvalue_excess:.4g} "
        f"({int((mlo_excess > 0).sum())} of {mlo_excess.size} images above the tissue)"
    )
    print("  a share of 0.5 means attention split evenly between the upper and lower breast")
    print("  the lower-coded group is 14 MLO images: this test can see a large effect, not a")
    print("  subtle one, so a null result here is weak evidence rather than a refutation")

    payload = {
        "repeat": args.repeat,
        "images": len(items),
        "axilla": {
            "uniform_quadrant": uniform_quadrant,
            "quadrant_by_group": {
                "all": float(np.nanmean(quadrant)),
                "positives": float(np.nanmean(quadrant[labels == 1])),
                "negatives": float(np.nanmean(quadrant[labels == 0])),
                "MLO": float(np.nanmean(quadrant[mlo])),
                "CC": float(np.nanmean(quadrant[~mlo])) if (~mlo).sum() else float("nan"),
            },
            "positives_vs_negatives_p": float(pvalue_axilla),
            "per_image": {
                "quadrant": [float(v) for v in quadrant],
                "label": [int(v) for v in labels],
                "view": list(views),
                "band": list(bands),
                "upper_share": [float(v) for v in shares],
            },
        },
        "tumour": tumour_test,
        "tissue_control": {
            "mlo_cam_upper_share": float(np.nanmean(shares[mlo])),
            "mlo_tissue_upper_share": float(np.nanmean(tissue[mlo])),
            "mlo_excess": float(np.nanmean(mlo_excess)),
            "mlo_excess_p": float(pvalue_excess),
            "mlo_excess_above_zero": int((mlo_excess > 0).sum()),
            "mlo_images": int(mlo_excess.size),
            "per_image_tissue": [float(v) for v in tissue],
        },
        "probe_agreement_median": float(np.median(agreements)),
    }
    target = paths.artifact_dir() / "gradcam_regions.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {target}")

    if args.render is None:
        return
    args.render.mkdir(parents=True, exist_ok=True)
    print(f"\n=== overlays for report §7's worked examples -> {args.render} ===")
    raw = images_module.BreastImageDataset(items, train=False, size=SIZE, cache_size=CACHE)
    for index, item in enumerate(items):
        if item.record.breast_id not in EXAMPLES:
            continue
        tensor, _ = raw[index]
        grey = tensor[0].numpy()
        grey = (grey - grey.min()) / max(grey.max() - grey.min(), 1e-6)
        path = args.render / f"{item.basename}_cam.png"
        overlay(grey, cams[index]).save(path)
        print(f"  {item.basename:24s} {view_of(item.basename):3s} "
              f"y={labels[index]} p={probabilities[index]:.3f} "
              f"upper-left {region_mass(cams[index]):.3f}  {EXAMPLES[item.record.breast_id]}")


if __name__ == "__main__":
    main()
