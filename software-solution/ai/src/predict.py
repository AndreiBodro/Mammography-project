"""Load a deployment bundle and predict one breast. The entry point an application calls.

:mod:`src.export_model` writes the bundle; this reads it. Everything here exists so that an
application cannot accidentally feed the model something different from what it was trained on,
which is the usual way a research model loses its accuracy on the way into production.

**Three traps this module closes.**

*Laterality.* Training preprocessing reads the side out of the RDBMC filename and mirrors every
image so the chest wall is on the left edge. An uploaded file has no such filename, so
:func:`predict` requires the side explicitly. Pass the wrong one and the model sees a mirrored
breast, which is exactly the kind of error that produces plausible-looking nonsense rather than a
crash.

*The text branch is not optional.* It is the stronger of the two: text alone scores PR-AUC 0.693
and the image alone 0.605. An application that sends only an image is running the weaker half of
the model, so :func:`predict` returns both branch probabilities and says which were available.

*The calibration applies to two branches, not one.* The bundle carries a Platt map that turns the
averaged score into a probability, and it was fitted on scores produced by **both** branches.
A one-branch score is a different quantity, so :func:`predict` leaves it uncalibrated and says so
in ``warnings`` rather than applying a map that was never measured on it.

*Nodal sentences must be scrubbed.* The report that accompanies a mammogram often states the
radiologist's own impression of the axilla, and the model was trained with those sentences
removed. Leaving them in at inference feeds the model something it never saw in training and
turns the prediction into a paraphrase of the radiologist. :func:`text_features` applies the same
redaction the training pipeline used.

    from src.predict import load_bundle, predict

    bundle = load_bundle()
    result = predict(bundle, ["left_mlo.png"], side="L", mammography_report="...")
    result["probability"], result["label"], result["operating_point"]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src import images as images_module
from src import labels, reports

DEFAULT_OPERATING_POINT = "sensitivity_90"


@dataclass
class Bundle:
    """Everything needed to score a breast, loaded once and reused."""

    directory: Path
    manifest: dict
    text_pipeline: object
    model: torch.nn.Module
    device: torch.device
    operating_point: str = DEFAULT_OPERATING_POINT
    warnings: list[str] = field(default_factory=list)

    @property
    def threshold(self) -> float:
        return float(self.manifest["operating_points"][self.operating_point]["threshold"])


def load_bundle(
    directory: Path | None = None, operating_point: str = DEFAULT_OPERATING_POINT
) -> Bundle:
    """Read a bundle from disk, downloading the ImageNet backbone if it is not cached.

    The backbone is not in the bundle. It is torchvision's public ImageNet ResNet-50, about 98 MB,
    fetched on first use into ``TORCH_HOME``. **Set that variable to an absolute path**: an empty
    ``XDG_CACHE_HOME``, which is the default on some machines, makes torch resolve its cache
    relatively and write 98 MB into whatever directory the server happened to start in.
    """
    import joblib

    from src.export_model import BACKBONE, deployment_dir
    from src.image_baseline import build_model, device

    directory = Path(directory) if directory else deployment_dir()
    manifest_path = directory / "bundle.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"no bundle at {directory}. The repository does not ship one, by design: run "
            f"`python -m src.export_model` to fit it. See documentation/INTEGRATION.md."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if operating_point not in manifest["operating_points"]:
        raise KeyError(
            f"{operating_point!r} is not in this bundle; "
            f"choose from {sorted(manifest['operating_points'])}"
        )

    target = device()
    model = build_model(BACKBONE, trainable_blocks=0)
    model.fc.load_state_dict(torch.load(directory / manifest["image"]["head_file"], map_location="cpu"))
    model = model.to(target).eval()

    return Bundle(
        directory=directory,
        manifest=manifest,
        text_pipeline=joblib.load(directory / manifest["text"]["pipeline_file"]),
        model=model,
        device=target,
        operating_point=operating_point,
    )


def text_features(side: str, mammography_report: str = "", ultrasound_report: str = "") -> str:
    """The one document the text branch scores, built exactly as training built it.

    Side segmentation first, so a bilateral report contributes only the findings for this breast
    and not the other one's; then nodal scrubbing; then normalisation.
    """
    parts = []
    for text in (mammography_report, ultrasound_report):
        if text and text.strip():
            parts.append(reports.segment(text).for_side(side, include_both=True))
    joined = "\n\n".join(part for part in parts if part.strip()).strip()
    return reports.normalise(labels.scrub_nodal(joined, marker=""))


def _apply_platt(probability: float, slope: float, intercept: float) -> float:
    """``expit(slope * logit(p) + intercept)``, the bundle's calibration map.

    Written out here with nothing but numpy so that an application importing this module needs no
    scipy and no pickled calibrator. Mirrors :func:`src.calibration.apply_platt`, which is the
    version the cross-validated measurement used.
    """
    eps = 1e-6
    clipped = min(max(float(probability), eps), 1.0 - eps)
    return float(1.0 / (1.0 + np.exp(-(slope * np.log(clipped / (1.0 - clipped)) + intercept))))


def preprocess_image(path: Path, side: str, cache_size: int) -> Image.Image:
    """:func:`src.images.preprocess` with the side given rather than parsed from a filename."""
    array = images_module.window(images_module.load_grayscale(Path(path)))
    top, left, bottom, right = images_module.tissue_bbox(array)
    array = array[top:bottom, left:right]
    array = images_module.standardise_laterality(array, side=side.upper()[:1])
    as_image = Image.fromarray((array * 255).astype(np.uint8), mode="L")
    return as_image.resize((cache_size, cache_size), Image.LANCZOS)


def image_probability(bundle: Bundle, image_paths: list, side: str) -> float | None:
    """Mean probability over this breast's views, or ``None`` if no image was supplied."""
    if not image_paths:
        return None
    cache_size = int(bundle.manifest["image"]["cache_size"])
    input_size = int(bundle.manifest["image"]["input_size"])
    transform = images_module.build_transforms(train=False, size=input_size)

    tensors = [
        transform(preprocess_image(Path(path), side, cache_size).convert("L"))
        for path in image_paths
    ]
    batch = torch.stack(tensors).to(bundle.device)
    with torch.no_grad():
        logits = bundle.model(batch)
        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    return float(np.mean(probabilities))


def predict(
    bundle: Bundle,
    image_paths: list | None = None,
    side: str = "",
    mammography_report: str = "",
    ultrasound_report: str = "",
) -> dict:
    """Probability of axillary adenopathy for one breast, with both branches reported separately.

    ``side`` is mandatory whenever an image is supplied, and is ``"L"`` or ``"R"``. Returns the
    fused probability, the branch probabilities behind it, the decision at the bundle's operating
    point, and any warning about a branch that was missing, which the caller should surface rather
    than hide: a one-branch prediction is a materially weaker prediction.
    """
    image_paths = list(image_paths or [])
    if image_paths and not side:
        raise ValueError(
            "side is required when an image is supplied: preprocessing mirrors the breast so the "
            "chest wall is on the left edge, and guessing it wrong feeds the model a mirror image"
        )

    document = text_features(side, mammography_report, ultrasound_report)
    text_probability = (
        float(bundle.text_pipeline.predict_proba([document])[0][1]) if document else None
    )
    image_prob = image_probability(bundle, image_paths, side)

    available = [p for p in (text_probability, image_prob) if p is not None]
    if not available:
        raise ValueError("nothing to score: supply at least one image or one report")
    raw = float(np.mean(available))

    warnings = []
    both_branches = text_probability is not None and image_prob is not None
    calibration_block = bundle.manifest.get("calibration")
    if calibration_block and both_branches:
        fused = float(
            _apply_platt(raw, calibration_block["slope"], calibration_block["intercept"])
        )
    else:
        fused = raw
        if calibration_block and not both_branches:
            warnings.append(
                "only one branch ran, so the fused score is NOT recalibrated: the bundle's Platt "
                "map was fitted on two-branch scores. Treat this probability as a ranking score "
                "rather than a calibrated risk"
            )
    if text_probability is None:
        warnings.append(
            "no report text: running the image branch alone, which scored PR-AUC 0.605 against "
            "0.768 for the pair"
        )
    if image_prob is None:
        warnings.append(
            "no image: running the text branch alone, which scored PR-AUC 0.693 against 0.768"
        )
    if not document.strip() and (mammography_report or ultrasound_report):
        warnings.append(
            "the report contained nothing for this side once segmented and scrubbed; "
            "check the side and whether the report is bilateral"
        )

    point = bundle.manifest["operating_points"][bundle.operating_point]
    return {
        "probability": round(fused, 4),
        "uncalibrated_probability": round(raw, 4),
        "calibrated": bool(calibration_block and both_branches),
        "positive": bool(fused >= bundle.threshold),
        "label": "adenopathy likely" if fused >= bundle.threshold else "adenopathy unlikely",
        "branches": {
            "text": None if text_probability is None else round(text_probability, 4),
            "image": None if image_prob is None else round(image_prob, 4),
            "images_scored": len(image_paths),
        },
        "operating_point": {
            "name": bundle.operating_point,
            "threshold": bundle.threshold,
            "sensitivity": point["sensitivity"],
            "specificity": point["specificity"],
            "npv": point["npv"],
            "ppv": point["ppv"],
        },
        "model": {
            "version": bundle.manifest["model"],
            "cross_validated_pr_auc": bundle.manifest["cross_validated_performance"]["pr_auc"],
        },
        "warnings": warnings,
        "disclaimer": "Research prototype. Not a medical device and not usable for diagnosis.",
    }


def main() -> None:
    """``python -m src.predict --image a.png --side L --report "..."``, for a smoke test."""
    import argparse

    parser = argparse.ArgumentParser(description="Score one breast with the deployment bundle.")
    parser.add_argument("--image", action="append", default=[], help="repeatable")
    parser.add_argument("--side", default="", help="L or R, required with an image")
    parser.add_argument("--report", default="", help="the mammography report, in Romanian")
    parser.add_argument("--ultrasound", default="", help="the ultrasound report, if any")
    parser.add_argument("--bundle", default=None)
    parser.add_argument("--operating-point", default=DEFAULT_OPERATING_POINT)
    args = parser.parse_args()

    bundle = load_bundle(args.bundle, operating_point=args.operating_point)
    result = predict(
        bundle,
        image_paths=args.image,
        side=args.side,
        mammography_report=args.report,
        ultrasound_report=args.ultrasound,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
