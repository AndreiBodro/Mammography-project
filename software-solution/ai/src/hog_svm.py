"""Classic baseline: HOG features + an SVM classifier.

HOG (Histogram of Oriented Gradients) turns each mammogram into a fixed-length vector describing
its edges and textures. An SVM then learns to separate normal from abnormal vectors. Nothing is
pretrained: HOG is a fixed recipe and the SVM is trained here on our own images, using the same
split as the ViT so the two models are compared on the same test set.

Run as a script::

    python -m src.hog_svm
"""

import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import IMAGE_DIR, Record, load_records, stratified_split

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "hog_svm.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics_hog_svm.json"

# Every image must be resized to the same size, otherwise the HOG vectors differ in length.
IMAGE_SIZE = 256
PIXELS_PER_CELL = 16
CELLS_PER_BLOCK = 2
ORIENTATIONS = 9

PARAM_GRID = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__kernel": ["linear", "rbf"],
}


def extract_features(record: Record) -> np.ndarray:
    with Image.open(IMAGE_DIR / f"{record.image_id}.png") as image:
        pixels = np.asarray(image.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE)))

    return hog(
        pixels,
        orientations=ORIENTATIONS,
        pixels_per_cell=(PIXELS_PER_CELL, PIXELS_PER_CELL),
        cells_per_block=(CELLS_PER_BLOCK, CELLS_PER_BLOCK),
        block_norm="L2-Hys",
    )


def to_arrays(records: list[Record]) -> tuple[np.ndarray, np.ndarray]:
    features = np.array([extract_features(record) for record in records])
    targets = np.array([record.target for record in records])
    return features, targets


def build_model() -> GridSearchCV:
    # SVMs are sensitive to feature scale, so standardise first.
    pipeline = make_pipeline(
        StandardScaler(),
        SVC(class_weight="balanced"),
    )
    # Recall is the project's primary metric: a missed abnormality is the costly error.
    return GridSearchCV(pipeline, PARAM_GRID, scoring="recall", cv=5)


def evaluate(model: GridSearchCV, features: np.ndarray, targets: np.ndarray) -> dict:
    predictions = model.predict(features)
    # Signed distance from the SVM boundary; ROC-AUC only needs scores that rank the images.
    scores = model.decision_function(features)

    return {
        "accuracy": accuracy_score(targets, predictions),
        "precision": precision_score(targets, predictions, zero_division=0),
        "recall": recall_score(targets, predictions, zero_division=0),
        "f1": f1_score(targets, predictions, zero_division=0),
        "roc_auc": roc_auc_score(targets, scores),
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
    }


def train() -> dict:
    train_records, val_records, test_records = stratified_split(load_records())

    # No epochs here, so there is nothing to monitor on a validation set. Train and val are merged
    # and 5-fold cross-validation inside GridSearchCV picks the hyperparameters instead.
    fit_records = train_records + val_records
    print(f"split: fit {len(fit_records)}  test {len(test_records)}")

    print("extracting HOG features...")
    x_fit, y_fit = to_arrays(fit_records)
    x_test, y_test = to_arrays(test_records)
    print(f"each image -> {x_fit.shape[1]} HOG features")

    model = build_model()
    model.fit(x_fit, y_fit)
    print(f"best params: {model.best_params_}  (cv recall {model.best_score_:.3f})")

    test_metrics = evaluate(model, x_test, y_test)
    print("TEST", {k: round(v, 3) for k, v in test_metrics.items() if k != "confusion_matrix"})
    print("confusion matrix (rows true [normal, abnormal]):")
    print(np.array(test_metrics["confusion_matrix"]))

    report = {
        "model": "HOG + SVM",
        "hog": {
            "image_size": IMAGE_SIZE,
            "pixels_per_cell": PIXELS_PER_CELL,
            "cells_per_block": CELLS_PER_BLOCK,
            "orientations": ORIENTATIONS,
        },
        "best_params": model.best_params_,
        "cv_recall": model.best_score_,
        "split": {"fit": len(fit_records), "test": len(test_records)},
        "test": test_metrics,
    }

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(model.best_estimator_, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {MODEL_PATH} and {METRICS_PATH}")
    return report


if __name__ == "__main__":
    train()
