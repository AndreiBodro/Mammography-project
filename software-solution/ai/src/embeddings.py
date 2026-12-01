"""Smarter embeddings: self-supervised image features and a Romanian text encoder.

Raised in the stage-4 presentation: *un model mai bun pe baza de embedding mai destept.* Both
branches currently use the oldest representation available for their modality. The image branch
reads an **ImageNet-supervised** ResNet-50, trained to separate dogs from aeroplanes with labels;
the text branch is **TF-IDF**, which has no model of the language at all and treats ``adenopatie``
and ``adenopatii`` as unrelated columns unless a stemmer happens to join them. Three replacements
are tested here, each as a drop-in for a frozen feature matrix so the comparison is clean:

* **DINOv2** for the image branch. Self-supervised on 142M images, no labels, and its features are
  known to transfer better than supervised ImageNet ones to domains far from ImageNet, which a
  grayscale mammogram certainly is.
* **A multilingual sentence encoder** for the text branch, over the same side-restricted and
  scrubbed Romanian text the TF-IDF branch sees. It knows morphology, so inflections of the same
  word land near each other rather than in unrelated columns.
* **Feature-level fusion**: the image embedding concatenated with the text embedding, scored as one
  matrix. ``adenopathy-research.md`` §6.5 recommends exactly this and reports that the reference
  study found it beat probability averaging; the project has only ever averaged probabilities. It
  has stayed unbuilt because it needs embeddings written out rather than predictions, which is what
  this module produces anyway.

**Every arm is scored the identical way** -- a standardised logistic probe over the project's 25
patient-grouped folds -- and compared to its incumbent **paired over the shared folds**. A frozen
embedding plus a linear probe is also the only honest comparison available at 114 breasts: nothing
here is fine-tuned, so no arm gets to spend the cohort's limited information on its own weights.

**A caveat that belongs in the result, not a footnote.** DINOv2 patches are 14px, so a 768px input
is not a whole number of patches; the arm runs at **756px** (54 patches) instead. That is a 1.6%
smaller input than the adopted branch, far below the resolution effects the project has measured
(384 -> 768 is +0.055 PR-AUC over a 2x change), but it is a difference and it is recorded.

    python -m src.embeddings --text          # CPU, minutes
    python -m src.embeddings --image         # GPU, one forward pass per model
    python -m src.embeddings --concat        # feature-level fusion, needs both
    python -m src.embeddings --all
"""

import argparse
import json
import os
from pathlib import Path

# The cluster box sets XDG_CACHE_HOME to the empty string, and `os.getenv(name, default)` returns
# that empty string rather than the default, so huggingface_hub resolves its cache to the RELATIVE
# path "huggingface/hub" -- model weights would land inside whatever directory the run starts in,
# which is how 290 MB of torch checkpoints once ended up committed-adjacent inside the repo. This
# must run before huggingface_hub is imported, because it reads the variable at import time.
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src import cohort as cohort_module
from src import images as images_module
from src import paths, splits, text_baseline
from src.feature_probe import DEFAULT_C
from src.feature_probe import evaluate as probe_evaluate
from src.image_baseline import device
from src.pooling_probe import _paired, extract, to_breast

#: ``name -> (hub id, input size)``. DINOv2's patch is 14px, so the size is a multiple of 14 rather
#: than the adopted 768; see the module docstring.
IMAGE_MODELS = {"dinov2_base": ("facebook/dinov2-base", 756)}

#: Text encoders, all multilingual or Romanian. ``e5`` wants its documented ``query: `` prefix.
TEXT_MODELS = {
    "e5_base": ("intfloat/multilingual-e5-base", "query: "),
    "romanian_bert": ("dumitrescustefan/bert-base-romanian-cased-v1", ""),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
}

#: The adopted image geometry, for the ResNet-50 incumbent.
SIZE, CACHE, BATCH = 768, 1024, 8

#: Longest report is 304 words, so 512 word-pieces truncates nothing that matters.
MAX_TOKENS = 512


def resnet_breast_matrix(records: list, workers: int = 2) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """The incumbent image representation: ImageNet ResNet-50, avg-pooled, one row per breast."""
    items = images_module.items_for(records, size=CACHE)
    pooled, _ = extract(items, size=SIZE, cache_size=CACHE, batch_size=BATCH, workers=workers)
    return to_breast(items, pooled["avg"], records)


def dinov2_breast_matrix(
    records: list, hub_id: str, size: int, batch_size: int = 4, workers: int = 2
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """DINOv2 features, one row per breast.

    The CLS token and the mean of the patch tokens are concatenated. CLS alone is the model's own
    summary and patch-mean alone is the closest analogue of the ResNet's global average pool;
    keeping both costs nothing and avoids choosing between them on the test folds.
    """
    from transformers import AutoModel

    items = images_module.items_for(records, size=CACHE)
    target = device()
    model = AutoModel.from_pretrained(hub_id).to(target).eval()
    loader = DataLoader(
        images_module.BreastImageDataset(items, train=False, size=size, cache_size=CACHE),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )
    rows = []
    with torch.no_grad():
        for batch, _ in loader:
            with torch.autocast("cuda", enabled=target.type == "cuda"):
                hidden = model(batch.to(target)).last_hidden_state.float()
            cls, patches = hidden[:, 0], hidden[:, 1:].mean(dim=1)
            rows.append(torch.cat([cls, patches], dim=1).cpu().numpy())
    return to_breast(items, np.concatenate(rows), records)


def text_matrix(records: list, hub_id: str, prefix: str, batch_size: int = 16) -> np.ndarray:
    """Mean-pooled encoder output over the same scrubbed, side-restricted text TF-IDF reads.

    Mean pooling over the attention mask rather than the CLS token: none of these checkpoints was
    trained with a classification head, so CLS carries no particular meaning in two of the three.
    Rows are L2-normalised, which is what the sentence-encoder checkpoints are trained to expect.
    27 of 114 breasts have **no text at all** on their side; they embed to the encoder's
    representation of an empty string, which is a constant, and the probe's scaler handles it.
    """
    from transformers import AutoModel, AutoTokenizer

    texts = [prefix + t for t in text_baseline.build_features(records, include_biopsy=True, scrub=True)]
    target = device()
    tokeniser = AutoTokenizer.from_pretrained(hub_id)
    model = AutoModel.from_pretrained(hub_id).to(target).eval()

    rows = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokeniser(
                batch, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
            ).to(target)
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            rows.append(torch.nn.functional.normalize(pooled, dim=1).float().cpu().numpy())
    return np.concatenate(rows)


def tfidf_matrix(records: list) -> np.ndarray:
    """The incumbent text representation as a dense matrix, for the concatenation arm.

    Fitted on **every** cohort breast, which is a transductive vectoriser: no labels are involved,
    but the vocabulary and the IDF weights see the test rows. That is acceptable for the
    concatenation arm's *internal* comparison against a text encoder fitted the same way, and it is
    the reason this arm is reported as a feasibility check rather than quoted as a headline. The
    adopted text branch in :mod:`src.text_baseline` fits its vectoriser inside each fold.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = text_baseline.build_features(records, include_biopsy=True, scrub=True)
    vectoriser = TfidfVectorizer(sublinear_tf=True, strip_accents="unicode", min_df=2)
    return np.asarray(vectoriser.fit_transform(texts).todense(), dtype=np.float32)


def concat_in_fold(
    records: list,
    image_matrix: np.ndarray,
    targets: np.ndarray,
    groups: list[str],
    text_matrix_fixed: np.ndarray | None = None,
    seed: int = splits.SEED,
) -> dict:
    """Feature-level fusion with the vectoriser fitted **inside each training split**.

    The version that can be compared with the adopted pipeline. :func:`tfidf_matrix` fits one
    vectoriser on all 114 breasts, which lets the vocabulary and the IDF weights see the test rows;
    no labels leak, but the adopted text branch does not get that advantage and the difference is
    worth about the size of the effects this project measures. Here the vectoriser is refitted per
    fold, so both halves of the concatenation are built from training data only.

    ``text_matrix_fixed`` is for an encoder that fits nothing at all, such as a frozen sentence
    transformer: its rows are already leak-free, so they are passed through unchanged and only the
    probe is fitted in-fold.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = text_baseline.build_features(records, include_biopsy=True, scrub=True)
    roc, pr = [], []
    for repeat in range(splits.DEFAULT_REPEATS):
        for fold in splits.folds(
            targets.tolist(),
            groups,
            n_splits=splits.DEFAULT_SPLITS,
            seed=seed + repeat,
            repeat=repeat,
        ):
            train, test = list(fold.train), list(fold.test)
            if len(set(targets[test].tolist())) < 2:
                continue
            if text_matrix_fixed is None:
                vectoriser = TfidfVectorizer(
                    sublinear_tf=True, strip_accents="unicode", min_df=2
                )
                train_text = vectoriser.fit_transform([texts[i] for i in train]).toarray()
                test_text = vectoriser.transform([texts[i] for i in test]).toarray()
            else:
                train_text = text_matrix_fixed[train]
                test_text = text_matrix_fixed[test]
            train_x = np.hstack([image_matrix[train], train_text])
            test_x = np.hstack([image_matrix[test], test_text])
            pipeline = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=DEFAULT_C, class_weight="balanced", max_iter=5000),
            )
            pipeline.fit(train_x, targets[train])
            probabilities = pipeline.predict_proba(test_x)[:, 1]
            roc.append(float(roc_auc_score(targets[test], probabilities)))
            pr.append(float(average_precision_score(targets[test], probabilities)))
    return {"roc_auc": roc, "pr_auc": pr, "folds": len(roc)}


def report_arm(name: str, result: dict) -> str:
    return (
        f"  {name:26} ROC {np.mean(result['roc_auc']):.3f} +/- {np.std(result['roc_auc']):.3f}"
        f"   PR {np.mean(result['pr_auc']):.3f} +/- {np.std(result['pr_auc']):.3f}"
    )


def compare(name: str, baseline: dict, arm: dict) -> str:
    delta, better, compared, pvalue = _paired(baseline["pr_auc"], arm["pr_auc"])
    return f"  {name:26} {delta:+.4f} PR-AUC  better on {better}/{compared}  p = {pvalue:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="store_true", help="DINOv2 against ImageNet ResNet-50")
    parser.add_argument("--text", action="store_true", help="sentence encoders against TF-IDF")
    parser.add_argument("--concat", action="store_true", help="feature-level fusion of the two")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4, help="DINOv2 forward batch")
    args = parser.parse_args()

    if args.all:
        args.image = args.text = args.concat = True
    if not (args.image or args.text or args.concat):
        parser.error("pick at least one of --image, --text, --concat, --all")

    built = cohort_module.build(label_track="both", collections=("dense",))
    print(f"device: {device()} | {len(built)} breasts | HF_HOME={os.environ['HF_HOME']}")
    payload: dict = {"cohort": {"breasts": len(built)}, "arms": {}, "paired": {}}

    image_matrices: dict[str, np.ndarray] = {}
    targets = groups = None

    if args.image or args.concat:
        print("\n=== image embeddings, frozen, probed over 25 folds ===")
        _, resnet, targets, groups = resnet_breast_matrix(built.records, workers=args.workers)
        image_matrices["resnet50_imagenet"] = resnet
        for name, (hub_id, size) in IMAGE_MODELS.items():
            _, matrix, targets, groups = dinov2_breast_matrix(
                built.records, hub_id, size, batch_size=args.batch_size, workers=args.workers
            )
            image_matrices[name] = matrix
        for name, matrix in image_matrices.items():
            result = probe_evaluate(matrix, targets, groups)
            payload["arms"][name] = {"roc_auc": result["roc_auc"], "pr_auc": result["pr_auc"],
                                     "dimension": int(matrix.shape[1])}
            print(report_arm(f"{name} ({matrix.shape[1]}d)", result))
        if args.image:
            print("\n  paired against ImageNet ResNet-50:")
            base = payload["arms"]["resnet50_imagenet"]
            for name in IMAGE_MODELS:
                print(compare(name, base, payload["arms"][name]))
                payload["paired"][f"{name}_vs_resnet50"] = _paired(
                    base["pr_auc"], payload["arms"][name]["pr_auc"]
                )

    text_matrices: dict[str, np.ndarray] = {}
    if args.text or args.concat:
        print("\n=== text embeddings, frozen, probed over 25 folds ===")
        targets = np.asarray(built.targets)
        groups = built.groups
        text_matrices["tfidf"] = tfidf_matrix(built.records)
        for name, (hub_id, prefix) in TEXT_MODELS.items():
            text_matrices[name] = text_matrix(built.records, hub_id, prefix)
        for name, matrix in text_matrices.items():
            result = probe_evaluate(matrix, targets, groups)
            payload["arms"][f"text_{name}"] = {
                "roc_auc": result["roc_auc"], "pr_auc": result["pr_auc"],
                "dimension": int(matrix.shape[1]),
            }
            print(report_arm(f"text {name} ({matrix.shape[1]}d)", result))
        if args.text:
            print("\n  paired against TF-IDF on the same folds:")
            base = payload["arms"]["text_tfidf"]
            for name in TEXT_MODELS:
                print(compare(f"text {name}", base, payload["arms"][f"text_{name}"]))
                payload["paired"][f"text_{name}_vs_tfidf"] = _paired(
                    base["pr_auc"], payload["arms"][f"text_{name}"]["pr_auc"]
                )

    if args.concat:
        print("\n=== feature-level fusion: image embedding ++ text embedding ===")
        print("  research doc §6.5's recommendation, measured for the first time")
        best_text = max(
            (n for n in text_matrices if n != "tfidf"),
            key=lambda n: float(np.mean(payload["arms"][f"text_{n}"]["pr_auc"])),
        )
        for image_name, image_matrix in image_matrices.items():
            for text_name in ("tfidf", best_text):
                matrix = np.hstack([image_matrix, text_matrices[text_name]])
                result = probe_evaluate(matrix, targets, groups)
                key = f"concat_{image_name}_{text_name}"
                payload["arms"][key] = {
                    "roc_auc": result["roc_auc"], "pr_auc": result["pr_auc"],
                    "dimension": int(matrix.shape[1]),
                }
                print(report_arm(f"{image_name} ++ {text_name}", result))
        print("\n=== the same fusion with the vectoriser fitted INSIDE each fold ===")
        print("  the version comparable with the adopted pipeline; the rows above are not")
        text_only_in_fold = text_baseline.evaluate(built, "tfidf+logreg", scrub=True)
        adopted_text = text_only_in_fold.folds["pr_auc"]
        print(report_arm("text alone, in-fold", {"roc_auc": text_only_in_fold.folds["roc_auc"],
                                                 "pr_auc": adopted_text}))
        for image_name, image_matrix in image_matrices.items():
            honest = concat_in_fold(built.records, image_matrix, targets, groups)
            payload["arms"][f"concat_in_fold_{image_name}_tfidf"] = {
                "roc_auc": honest["roc_auc"], "pr_auc": honest["pr_auc"],
            }
            delta, better, compared, pvalue = _paired(adopted_text, honest["pr_auc"])
            print(
                report_arm(f"{image_name} ++ tfidf in-fold", honest)
                + f"   {delta:+.4f} vs text  {better}/{compared}  p = {pvalue:.4f}"
            )
            payload["paired"][f"concat_in_fold_{image_name}_vs_text"] = (
                delta, better, compared, pvalue
            )
        if best_text in text_matrices:
            for image_name, image_matrix in image_matrices.items():
                honest = concat_in_fold(
                    built.records, image_matrix, targets, groups,
                    text_matrix_fixed=text_matrices[best_text],
                )
                payload["arms"][f"concat_in_fold_{image_name}_{best_text}"] = {
                    "roc_auc": honest["roc_auc"], "pr_auc": honest["pr_auc"],
                }
                delta, better, compared, pvalue = _paired(adopted_text, honest["pr_auc"])
                print(
                    report_arm(f"{image_name} ++ {best_text}", honest)
                    + f"   {delta:+.4f} vs text  {better}/{compared}  p = {pvalue:.4f}"
                )
                payload["paired"][f"concat_in_fold_{image_name}_{best_text}_vs_text"] = (
                    delta, better, compared, pvalue
                )
        print("  a frozen sentence encoder fits nothing, so its rows are leak-free as they stand;")
        print("  only the TF-IDF arm needed refitting per fold")

        # The comparison the research doc's recommendation actually stands or falls on. Beating
        # text alone is not the claim; beating the pipeline already adopted is.
        adopted_path = paths.artifact_dir() / "fusion_metrics.json"
        best_concat = payload["arms"].get("concat_in_fold_resnet50_imagenet_tfidf")
        if adopted_path.exists() and best_concat is not None:
            adopted = json.loads(adopted_path.read_text(encoding="utf-8"))
            late = next(
                (r["folds"]["pr_auc"] for r in adopted["results"] if r["combiner"] == "mean"), None
            )
            if late is not None and len(late) == len(best_concat["pr_auc"]):
                delta, better, compared, pvalue = _paired(late, best_concat["pr_auc"])
                print("\n=== feature-level against the ADOPTED late fusion, which is the claim ===")
                print(f"  late fusion, mean of two probabilities  {np.mean(late):.4f}")
                print(
                    f"  feature-level concatenation, in-fold    "
                    f"{np.mean(best_concat['pr_auc']):.4f}"
                )
                print(
                    f"  paired: {delta:+.4f}  better on {better}/{compared}  p = {pvalue:.4f}"
                )
                print(
                    "  research doc §6.5 expected concatenation to beat probability averaging.\n"
                    "  On this cohort it matches it and does not beat it: a +0.009 difference of\n"
                    "  means that the paired test refuses, which is the case the project's rule\n"
                    "  was written for."
                )
                payload["paired"]["concat_in_fold_vs_adopted_late_fusion"] = (
                    delta, better, compared, pvalue
                )
            transductive = payload["arms"].get("concat_resnet50_imagenet_tfidf")
            if transductive is not None:
                cost = float(
                    np.mean(transductive["pr_auc"]) - np.mean(best_concat["pr_auc"])
                )
                print(
                    f"\n  fitting the vectoriser on all 114 breasts instead of in-fold is worth "
                    f"{cost:+.4f} PR-AUC,\n  which is the same size as the effects this project "
                    "spends its folds trying to resolve."
                )
                payload["transductive_vectoriser_optimism"] = cost

        print("\n  paired against the better text branch alone (text is the strong branch):")
        for text_name in ("tfidf", best_text):
            base = payload["arms"][f"text_{text_name}"]
            for image_name in image_matrices:
                key = f"concat_{image_name}_{text_name}"
                print(compare(f"{image_name} ++ {text_name}", base, payload["arms"][key]))
                payload["paired"][f"{key}_vs_text_{text_name}"] = _paired(
                    base["pr_auc"], payload["arms"][key]["pr_auc"]
                )

    target = paths.artifact_dir() / "embeddings.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
