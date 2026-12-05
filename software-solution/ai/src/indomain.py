"""In-domain pretraining: can a backbone that has seen mammograms beat one that has seen ImageNet?

Queue item 1 of :doc:`stage5-improvements`. The image branch runs on ImageNet-supervised ResNet-50
features, and :mod:`src.embeddings` showed that swapping them for a stronger *general* model loses:
DINOv2 scored 0.053 below ResNet-50. That tested a better backbone, not a closer domain. This
module tests the closer domain, which is the hypothesis that result left open.

**The data this is possible with, and its one honest restriction.** The collection publishes 494
2D mammograms and the adenopathy cohort uses 142. The other 352 were never opened. 120 of them,
though, belong to patients who *do* have a cohort breast, usually the contralateral side, and a
backbone that has seen a test patient's other breast is a transduction this project has been
careful to avoid elsewhere. So pretraining uses only the **227 images from 132 patients that share
no patient with the cohort**. The backbone therefore never sees a cohort patient in any form, which
means it can be frozen afterwards and compared with the ImageNet backbone with no leakage argument
to make at all. The 352-image version would be larger and would need that argument; it is not run.

**What the auxiliary labels are, and why to expect little.** Nothing nodal is used. The three
targets are whether a mass is present (93 against 134), breast composition C or D (170 against 57)
and benign against healthy (146 against 78). The population is the problem, and it is worth
stating before the run rather than after:

====================  ==============================  ========================
Field                 Pretraining pool                Adenopathy cohort
====================  ==============================  ========================
classification        146 benign, 78 healthy, 3 mal.  114 malignant
BI-RADS               104 at 2, 78 at 1, 40 at 4      95 at 5, 19 at 4
====================  ==============================  ========================

The auxiliary task is therefore "is this dense breast normal", asked of mostly normal breasts,
while the target task is "does this malignant breast have nodal spread". The transfer that could
plausibly survive that gap is low-level: mammographic texture, the intensity distribution, the
scanner. The discriminative direction almost certainly does not.

**Two arms, because those are two different claims.**

``bn_adapt`` recomputes the backbone's BatchNorm running statistics on the in-domain images and
changes no weight at all. It is the cheapest domain adaptation there is, it needs no labels and no
backward pass, and it isolates one question: are ImageNet's activation statistics simply wrong for
mammograms? This project has a scar from exactly this layer. :mod:`src.image_baseline` once left
BatchNorm updating under a frozen backbone and put the branch below chance, which is recorded in
the handoff as the frozen-backbone BatchNorm bug. Here the update is deliberate, measured and
confined to this module.

``finetune`` additionally trains ``layer4`` and the three heads on the auxiliary labels. Earlier
blocks stay frozen and in eval mode, which keeps the memory within a GTX 1080 and keeps the bug
above from reappearing by accident.

Both are scored exactly as :mod:`src.embeddings` scores a representation: frozen features, mean
pooled per breast, the probe at C = 0.01, the project's 25 folds, paired against the ImageNet arm
recomputed in the same run so the folds are identical.

**The auxiliary AUC is reported first and is not a result.** If the pretraining cannot learn its
own task, a null downstream says nothing, so the module holds out a patient-grouped fifth of the
pretraining pool and prints what the heads reach on it. That number exists to make the downstream
result readable, not to be quoted.

A cache of its own is built under ``data/processed_indomain``, so the adopted 1024px cache and
every committed run stay untouched.

    python -m src.indomain                  # both arms against ImageNet features
    python -m src.indomain --fusion         # and against the text branch
    python -m src.indomain --epochs 40
"""

import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src import cohort as cohort_module
from src import feature_probe, fetch_images, fusion, paths, rdbmc, splits, text_baseline
from src.image_baseline import BACKBONES, device
from src.schema import BreastRecord

CACHE_SIZE, INPUT_SIZE, BATCH = 1024, 768, 8

#: The auxiliary targets. Each is a binary question answerable from the image alone, and none of
#: them is nodal. ``mass`` is the closest to the target task and ``density`` the furthest.
AUXILIARY = ("mass", "density", "benign")

ARMS = ("imagenet", "bn_adapt", "finetune")

SEED = splits.SEED


def _p(value: float) -> str:
    """A p-value never prints as 0.0000: that claims a precision the test cannot deliver."""
    return "p < 0.0001" if value < 0.0001 else f"p = {value:.4f}"


def pretraining_set(records: list[BreastRecord], cohort_patients: set[str]) -> list[str]:
    """Published mammograms whose patient has no cohort breast, and which have a metadata row."""
    by_code = {record.breast_id.split("-", 1)[1]: record for record in records}
    found = []
    for path in sorted(fetch_images.png_dir().glob("*_MAM.png")):
        name = path.stem
        if name.split("_")[0] in cohort_patients:
            continue
        if "_".join(name.split("_")[:4]) in by_code:
            found.append(name)
    return found


def auxiliary_targets(names: list[str], records: list[BreastRecord]) -> np.ndarray:
    """One row per image, one column per auxiliary question, as 0/1 floats."""
    by_code = {record.breast_id.split("-", 1)[1]: record for record in records}
    rows = []
    for name in names:
        record = by_code["_".join(name.split("_")[:4])]
        rows.append(
            [
                1.0 if record.mass_present else 0.0,
                1.0 if (record.composition or "").upper() == "D" else 0.0,
                1.0 if (record.classification or "") == "benign" else 0.0,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def trunk() -> torch.nn.Module:
    """ResNet-50 up to its last convolutional block, ImageNet initialised."""
    constructor, weights, _ = BACKBONES["resnet50"]
    return torch.nn.Sequential(*list(constructor(weights=weights).children())[:-2])


class AuxiliaryImages(torch.utils.data.Dataset):
    """Cached images by basename with their auxiliary labels.

    :class:`src.images.BreastImageDataset` cannot serve this set: it yields the adenopathy target
    and raises when a record has none, and these images are deliberately from breasts the cohort
    never includes. The preprocessing and the transforms are the project's own, so the pixels a
    pretraining pass sees are the pixels the probe will see.
    """

    def __init__(self, names: list[str], labels: np.ndarray, train: bool) -> None:
        from src import images as images_module

        self.names = names
        self.labels = labels
        self.transform = images_module.build_transforms(train, INPUT_SIZE)
        self.cache_path = images_module.cache_path

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int):
        from PIL import Image

        with Image.open(self.cache_path(self.names[index], CACHE_SIZE)) as image:
            tensor = self.transform(image.convert("L"))
        return tensor, torch.from_numpy(self.labels[index])


def _worker_seed(worker_id: int) -> None:
    """Give every dataloader worker the same stream on every run."""
    import random

    seed = SEED + worker_id
    np.random.seed(seed)
    random.seed(seed)


def make_deterministic() -> None:
    """Pin everything that would otherwise make a *trained* run unrepeatable.

    Found the hard way, and worth recording rather than fixing silently. Two runs of this module
    with the same seed but without these three lines returned held-out AUCs of 0.714 and 0.675 and
    fused scores of 0.589 and 0.602. The verdict did not move, both runs giving -0.200 PR-AUC on
    1 of 25 folds, but a project that quotes numbers to three decimals should be able to reproduce
    them. ``torch.manual_seed`` alone is not enough: cuDNN picks convolution algorithms by
    benchmarking, and the fastest backward kernels accumulate non-deterministically.

    The frozen arms never needed this. A forward pass through a fixed backbone was already exact,
    which is why every probe result in this project reproduces. :mod:`src.image_baseline` does not
    set these either, so its trained numbers carry the same small uncertainty.
    """
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def image_loader(
    names: list[str], labels: np.ndarray, train: bool, batch_size: int = BATCH
) -> DataLoader:
    """Auxiliary images, shuffled and augmented for training, in order for anything else."""
    return DataLoader(
        AuxiliaryImages(names, labels, train),
        batch_size=batch_size,
        shuffle=train,
        num_workers=2,
        worker_init_fn=_worker_seed,
        generator=torch.Generator().manual_seed(SEED),
    )


def adapt_batchnorm(model: torch.nn.Module, loader: DataLoader, target: torch.device) -> int:
    """Recompute every BatchNorm's running statistics on in-domain images, changing no weight.

    ``momentum=None`` makes each layer accumulate a true running average over the pass rather than
    an exponential one, so the result does not depend on the order images arrive in.
    """
    layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
    model.train()
    with torch.no_grad():
        for batch, _ in loader:
            model(batch.to(target))
    model.eval()
    for layer in layers:
        layer.momentum = 0.1  # back to the default, so a later fine-tune behaves normally
    return len(layers)


def finetune(
    model: torch.nn.Module,
    names: list[str],
    targets: np.ndarray,
    groups: list[str],
    target_device: torch.device,
    epochs: int,
) -> dict:
    """Train ``layer4`` and three linear heads on the auxiliary labels.

    Earlier blocks stay frozen *and in eval mode*: with ``requires_grad=False`` alone their
    BatchNorm layers would keep updating their running statistics, which is the bug that once put
    the image branch below chance.
    """
    torch.manual_seed(SEED)
    held_out = sorted({group for group in groups})[:: 5]  # a patient-grouped fifth, deterministic
    train_index = [i for i, group in enumerate(groups) if group not in set(held_out)]
    test_index = [i for i, group in enumerate(groups) if group in set(held_out)]

    frozen = torch.nn.Sequential(*list(model.children())[:-1]).to(target_device).eval()
    for parameter in frozen.parameters():
        parameter.requires_grad = False
    block = list(model.children())[-1].to(target_device)
    heads = torch.nn.Linear(2048, len(AUXILIARY)).to(target_device)

    optimiser = torch.optim.Adam(
        list(block.parameters()) + list(heads.parameters()), lr=1e-4, weight_decay=1e-4
    )
    loss_function = torch.nn.BCEWithLogitsLoss()
    train_names = [names[i] for i in train_index]
    train_labels = targets[train_index]
    loader = image_loader(train_names, train_labels, train=True)

    history = []
    for _ in range(epochs):
        block.train()
        heads.train()
        total, seen = 0.0, 0
        for batch, labels in loader:
            with torch.no_grad():
                features = frozen(batch.to(target_device))
            pooled = block(features).mean(dim=(2, 3))
            loss = loss_function(heads(pooled), labels.to(target_device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * batch.shape[0]
            seen += batch.shape[0]
        history.append(total / max(seen, 1))

    block.eval()
    heads.eval()
    scores = []
    with torch.no_grad():
        predictions = []
        for batch, _ in image_loader(
            [names[i] for i in test_index], targets[test_index], train=False
        ):
            features = block(frozen(batch.to(target_device))).mean(dim=(2, 3))
            predictions.append(torch.sigmoid(heads(features)).cpu().numpy())
        predicted = np.concatenate(predictions) if predictions else np.zeros((0, len(AUXILIARY)))
    for column, name in enumerate(AUXILIARY):
        truth = targets[test_index, column]
        scores.append(
            (name, float(roc_auc_score(truth, predicted[:, column])) if len(set(truth)) > 1 else float("nan"))
        )
    return {"loss": history, "held_out_auc": scores, "held_out_images": len(test_index)}


def cohort_features(model: torch.nn.Module, items: list, target: torch.device) -> np.ndarray:
    """Average-pooled features for every cohort image, in the order ``items`` gives."""
    from src import images as images_module

    model.eval()
    dataset = images_module.BreastImageDataset(
        items, train=False, size=INPUT_SIZE, cache_size=CACHE_SIZE
    )
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=2)
    out = []
    with torch.no_grad():
        for batch, _ in loader:
            out.append(model(batch.to(target)).float().mean(dim=(2, 3)).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", action="store_true", help="combine each arm with text")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--cache-dir", default=str(paths.data_dir() / "processed_indomain"))
    args = parser.parse_args()

    os.environ["MIRPR_CACHE_DIR"] = args.cache_dir
    make_deterministic()
    from src import images as images_module
    from src import pooling_probe

    built = cohort_module.build(label_track="both", collections=("dense",))
    records, _ = rdbmc.load()
    cohort_patients = {record.local_patient_id for record in built.records}
    print(built.summary().splitlines()[0])

    pretrain_names = pretraining_set(records, cohort_patients)
    cohort_names = sorted(
        path.stem
        for path in fetch_images.png_dir().glob("*_MAM.png")
        if "_".join(path.stem.split("_")[:4])
        in {r.breast_id.split("-", 1)[1] for r in built.records}
    )
    aux = auxiliary_targets(pretrain_names, records)
    groups = [name.split("_")[0] for name in pretrain_names]
    print(
        f"\npretraining on {len(pretrain_names)} images over {len(set(groups))} patients, "
        f"none of them a cohort patient"
    )
    for column, name in enumerate(AUXILIARY):
        print(f"  {name:8} positive in {int(aux[:, column].sum()):3} of {len(aux)}")

    print(f"\nbuilding the cache under {args.cache_dir}")
    print(f"  {images_module.build_cache(sorted(set(pretrain_names) | set(cohort_names)), size=CACHE_SIZE)}")

    items = images_module.items_for(built.records, size=CACHE_SIZE)
    covered = {item.record.breast_id for item in items}
    print(f"{len(items)} cohort images over {len(covered)} breasts")

    target_device = device()
    payload: dict = {
        "pretraining": {
            "images": len(pretrain_names),
            "patients": len(set(groups)),
            "auxiliary": {name: int(aux[:, i].sum()) for i, name in enumerate(AUXILIARY)},
        },
        "arms": {},
    }
    per_fold: dict[str, list[float]] = {}
    out_of_fold: dict[str, dict] = {}

    for arm in ARMS:
        model = trunk().to(target_device).eval()
        if arm == "bn_adapt":
            layers = adapt_batchnorm(model, image_loader(pretrain_names, aux, train=False), target_device)
            print(f"\n{arm}: recomputed {layers} BatchNorm layers on the in-domain images")
        elif arm == "finetune":
            adapt_batchnorm(model, image_loader(pretrain_names, aux, train=False), target_device)
            report = finetune(model, pretrain_names, aux, groups, target_device, args.epochs)
            payload["pretraining"]["finetune"] = report
            print(f"\n{arm}: {args.epochs} epochs, loss {report['loss'][0]:.3f} -> {report['loss'][-1]:.3f}")
            print(f"  held out {report['held_out_images']} images:")
            for name, score in report["held_out_auc"]:
                print(f"    {name:8} AUC {score:.3f}")

        features = cohort_features(model, items, target_device)
        ids, matrix, breast_targets, pooled_groups = pooling_probe.to_breast(
            items, features, built.records
        )
        result = feature_probe.evaluate(matrix, breast_targets, pooled_groups)
        per_fold[arm] = result["pr_auc"]
        out_of_fold[arm] = pooling_probe.probe_out_of_fold(
            ids, matrix, breast_targets, pooled_groups
        )
        payload["arms"][arm] = {"roc_auc": result["roc_auc"], "pr_auc": result["pr_auc"]}
        print(
            f"  {arm:9} ROC {np.mean(result['roc_auc']):.3f} +/- {np.std(result['roc_auc']):.3f}   "
            f"PR {np.mean(result['pr_auc']):.3f} +/- {np.std(result['pr_auc']):.3f}"
        )
        del model
        torch.cuda.empty_cache()

    print("\n=== paired against ImageNet features, same folds ===")
    for arm in ("bn_adapt", "finetune"):
        delta, better, compared, pvalue = pooling_probe._paired(per_fold["imagenet"], per_fold[arm])
        payload["arms"][arm]["vs_imagenet"] = {
            "delta": delta, "better": better, "compared": compared, "p": pvalue
        }
        print(
            f"  {arm:9} {delta:+.4f} PR-AUC   better on {better}/{compared}  {_p(pvalue)}"
        )

    if args.fusion:
        text = text_baseline.evaluate(built, "tfidf+logreg", scrub=True)
        print("\n=== fused with text, paired against text + ImageNet features ===")
        baseline = None
        for arm in ARMS:
            pair, _ = fusion.evaluate(built, text.out_of_fold, out_of_fold[arm])
            folds = {r.combiner: r for r in pair}["mean"].folds["pr_auc"]
            payload["arms"][arm]["fused_with_text_pr_auc"] = folds
            if baseline is None:
                baseline = folds
                print(f"  text + {arm:9} PR {np.nanmean(folds):.3f}   (the comparison baseline)")
                continue
            delta, better, compared, pvalue = pooling_probe._paired(baseline, folds)
            print(
                f"  text + {arm:9} PR {np.nanmean(folds):.3f}   {delta:+.4f}   "
                f"better on {better}/{compared}  {_p(pvalue)}"
            )

    out = paths.artifact_dir() / "indomain_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
