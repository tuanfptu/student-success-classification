"""Reproducible multiclass baseline for the student-success dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "Target"


class NearestCentroidClassifier:
    """Standardized nearest-centroid classifier with no external ML dependency."""

    def fit(self, features: pd.DataFrame, target: pd.Series):
        self.columns = [column for column in features.columns if column != "id"]
        matrix = features[self.columns].apply(pd.to_numeric, errors="coerce")
        self.medians = matrix.median().fillna(0.0)
        values = matrix.fillna(self.medians).to_numpy(float)
        self.means = values.mean(axis=0)
        self.scales = values.std(axis=0)
        self.scales[self.scales == 0] = 1.0
        standardized = (values - self.means) / self.scales
        self.classes = np.array(sorted(target.unique()))
        self.centroids = np.vstack([standardized[target.to_numpy() == label].mean(axis=0) for label in self.classes])
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        matrix = features.reindex(columns=self.columns).apply(pd.to_numeric, errors="coerce")
        values = matrix.fillna(self.medians).to_numpy(float)
        standardized = (values - self.means) / self.scales
        distances = ((standardized[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        return self.classes[np.argmin(distances, axis=1)]


def stratified_split(target: pd.Series, test_fraction: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_indices, validation_indices = [], []
    for label in sorted(target.unique()):
        indices = np.flatnonzero(target.to_numpy() == label)
        rng.shuffle(indices)
        cut = int(len(indices) * (1 - test_fraction))
        train_indices.extend(indices[:cut])
        validation_indices.extend(indices[cut:])
    return np.array(sorted(train_indices)), np.array(sorted(validation_indices))


def classification_report(actual: np.ndarray, predicted: np.ndarray) -> dict:
    labels = sorted(set(actual) | set(predicted))
    per_class = {}
    for label in labels:
        tp = int(np.sum((actual == label) & (predicted == label)))
        fp = int(np.sum((actual != label) & (predicted == label)))
        fn = int(np.sum((actual == label) & (predicted != label)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": int(np.sum(actual == label))}
    return {
        "accuracy": float(np.mean(actual == predicted)),
        "macro_f1": float(np.mean([values["f1"] for values in per_class.values()])),
        "per_class": per_class,
    }


def run(project_dir: Path) -> dict:
    train = pd.read_csv(project_dir / "train.csv")
    test = pd.read_csv(project_dir / "test.csv")
    train_idx, validation_idx = stratified_split(train[TARGET])
    model = NearestCentroidClassifier().fit(train.iloc[train_idx].drop(columns=TARGET), train.iloc[train_idx][TARGET])
    validation_prediction = model.predict(train.iloc[validation_idx].drop(columns=TARGET))
    report = classification_report(train.iloc[validation_idx][TARGET].to_numpy(), validation_prediction)
    final_model = NearestCentroidClassifier().fit(train.drop(columns=TARGET), train[TARGET])
    submission = pd.DataFrame({"id": test["id"], TARGET: final_model.predict(test)})
    artifacts = project_dir / "artifacts"
    artifacts.mkdir(exist_ok=True)
    submission.to_csv(artifacts / "submission.csv", index=False)
    (artifacts / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the student-success classifier")
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(run(args.project_dir), indent=2))


if __name__ == "__main__":
    main()
