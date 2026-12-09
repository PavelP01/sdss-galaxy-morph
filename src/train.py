"""Train and evaluate the fixed image and spectrum baselines.

Step 3 of spec v3.0. Models are selected by validation F1-macro and are
saved with their preprocessing pipelines; the test set is never used for
selection or fitting.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"

FEATURE_FILES = {
    "image": "features_cv.csv",
    "spectrum": "features_spectra.csv",
}
TRACK_MODELS = {
    "image": ("svc", "random_forest"),
    "spectrum": ("svc", "random_forest", "hist_gradient_boosting"),
}
MODEL_LABELS = {
    "svc": "SVC (RBF)",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}


def load_config() -> dict:
    with open(ROOT / "config" / "config.yaml") as fh:
        return yaml.safe_load(fh)


def make_split(sample: pd.DataFrame, project_cfg: dict) -> dict[str, list[int]]:
    """Return the reproducible 70/15/15 stratified object-id split."""
    if sample["objid"].duplicated().any():
        raise ValueError("sample objid values must be unique")
    seed = int(project_cfg["seed"])
    validation_size = float(project_cfg["val_size"])
    test_size = float(project_cfg["test_size"])
    holdout_size = validation_size + test_size
    if not 0.0 < test_size < holdout_size < 1.0:
        raise ValueError("invalid validation/test sizes")

    objids = sample["objid"].to_numpy(dtype=np.int64)
    labels = sample["label"].to_numpy()
    train_ids, holdout_ids, _, holdout_labels = train_test_split(
        objids,
        labels,
        test_size=holdout_size,
        random_state=seed,
        stratify=labels,
    )
    validation_ids, test_ids = train_test_split(
        holdout_ids,
        test_size=test_size / holdout_size,
        random_state=seed,
        stratify=holdout_labels,
    )
    return {
        "train": train_ids.astype(int).tolist(),
        "validation": validation_ids.astype(int).tolist(),
        "test": test_ids.astype(int).tolist(),
    }


def load_track_data(sample: pd.DataFrame, feature_path: Path) -> pd.DataFrame:
    """Join labels to one feature matrix by objid, without metadata columns."""
    features = pd.read_csv(feature_path)
    if features.columns[0] != "objid" or features["objid"].duplicated().any():
        raise ValueError(f"invalid objid column in {feature_path}")
    data = sample[["objid", "label"]].merge(
        features, on="objid", how="left", validate="one_to_one"
    )
    if len(data) != len(sample) or data.isna().any().any():
        raise ValueError(f"features do not cover the sample: {feature_path}")
    feature_values = data.drop(columns=["objid", "label"]).to_numpy(dtype=float)
    if not np.isfinite(feature_values).all():
        raise ValueError(f"non-finite features in {feature_path}")
    return data.set_index("objid")


def build_model(model_name: str, seed: int, class_weight: str) -> Pipeline | object:
    """Build a default sklearn estimator, adding only required fixed settings."""
    if model_name == "svc":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", class_weight=class_weight)),
            ]
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            class_weight=class_weight,
            random_state=seed,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(f"unknown model: {model_name}")


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    classes: list[str],
) -> tuple[dict, list[dict], np.ndarray]:
    """Calculate global and per-class metrics in the fixed class order."""
    summary = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=classes,
        zero_division=0,
    )
    per_class = [
        {
            "class": class_name,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, class_name in enumerate(classes)
    ]
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    return summary, per_class, matrix


def save_confusion_matrix(
    matrix: np.ndarray,
    classes: list[str],
    track: str,
    model_name: str,
    split_name: str,
) -> None:
    stem = f"{track}_{model_name}_{split_name}_confusion"
    table = pd.DataFrame(matrix, index=classes, columns=classes)
    table.index.name = "true_label"
    table.to_csv(METRICS / f"{stem}.csv")

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        table,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        square=True,
        ax=ax,
    )
    ax.set(
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{track.capitalize()}: {MODEL_LABELS[model_name]} ({split_name})",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / f"{stem}.png", dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    project_cfg = cfg["project"]
    classes = list(project_cfg["classes"])
    seed = int(project_cfg["seed"])
    selection_metric = cfg["training"]["selection_metric"]
    class_weight = cfg["training"]["class_weight"]
    if selection_metric != "f1_macro":
        raise ValueError("spec v3.0 requires validation F1-macro model selection")

    for directory in (PROCESSED, MODELS, METRICS, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(RAW / "sample.csv")
    split = make_split(sample, project_cfg)
    split_payload = {
        "seed": seed,
        "method": "two-stage stratified train_test_split (70/15/15)",
        "classes": classes,
        **split,
    }
    with open(PROCESSED / "split.json", "w") as fh:
        json.dump(split_payload, fh, indent=2)
        fh.write("\n")

    metrics_rows: list[dict] = []
    per_class_rows: list[dict] = []
    fitted_models: dict[tuple[str, str], object] = {}
    predictions: dict[tuple[str, str, str], np.ndarray] = {}

    for track, feature_file in FEATURE_FILES.items():
        data = load_track_data(sample, PROCESSED / feature_file)
        features = data.drop(columns="label")
        labels = data["label"]
        for model_name in TRACK_MODELS[track]:
            model = build_model(model_name, seed, class_weight)
            model.fit(features.loc[split["train"]], labels.loc[split["train"]])
            fitted_models[track, model_name] = model

            for split_name in ("validation", "test"):
                objids = split[split_name]
                y_true = labels.loc[objids]
                y_pred = model.predict(features.loc[objids])
                predictions[track, model_name, split_name] = y_pred
                summary, per_class, matrix = evaluate_predictions(
                    y_true, y_pred, classes
                )
                metrics_rows.append(
                    {
                        "track": track,
                        "model": model_name,
                        "split": split_name,
                        **summary,
                    }
                )
                per_class_rows.extend(
                    {
                        "track": track,
                        "model": model_name,
                        "split": split_name,
                        **row,
                    }
                    for row in per_class
                )
                save_confusion_matrix(
                    matrix, classes, track, model_name, split_name
                )
                print(
                    f"{track:8s} {model_name:23s} {split_name:10s} "
                    f"F1-macro={summary['f1_macro']:.4f}",
                    flush=True,
                )

    validation_metrics = pd.DataFrame(metrics_rows).query("split == 'validation'")
    selection: dict[str, dict] = {}
    for track in TRACK_MODELS:
        candidates = validation_metrics.query("track == @track")
        best_index = candidates[selection_metric].idxmax()
        best = candidates.loc[best_index]
        model_name = str(best["model"])
        model_path = MODELS / f"{track}.joblib"
        joblib.dump(fitted_models[track, model_name], model_path)
        test_score = next(
            row["f1_macro"]
            for row in metrics_rows
            if row["track"] == track
            and row["model"] == model_name
            and row["split"] == "test"
        )
        selection[track] = {
            "model": model_name,
            "model_label": MODEL_LABELS[model_name],
            "model_path": str(model_path.relative_to(ROOT)),
            "validation_f1_macro": float(best[selection_metric]),
            "test_f1_macro": float(test_score),
            "n_features": int(
                load_track_data(sample, PROCESSED / FEATURE_FILES[track]).shape[1]
                - 1
            ),
            "n_train": len(split["train"]),
        }

    for row in metrics_rows:
        row["selected"] = (
            selection[row["track"]]["model"] == row["model"]
        )
    metrics = pd.DataFrame(metrics_rows)
    metrics.query("split == 'validation'").to_csv(
        METRICS / "validation_metrics.csv", index=False
    )
    metrics.query("split == 'test'").to_csv(
        METRICS / "test_metrics.csv", index=False
    )
    pd.DataFrame(per_class_rows).to_csv(
        METRICS / "per_class_metrics.csv", index=False
    )

    labels_by_id = sample.set_index("objid")["label"]
    test_predictions = pd.DataFrame(
        {
            "objid": split["test"],
            "true": labels_by_id.loc[split["test"]].to_numpy(),
            "pred_image": predictions[
                "image", selection["image"]["model"], "test"
            ],
            "pred_spectrum": predictions[
                "spectrum", selection["spectrum"]["model"], "test"
            ],
        }
    )
    test_predictions.to_csv(METRICS / "test_predictions.csv", index=False)
    selection_payload = {
        "seed": seed,
        "selection_split": "validation",
        "selection_metric": selection_metric,
        "class_weight_svc_rf": class_weight,
        "classes": classes,
        "tracks": selection,
    }
    with open(METRICS / "model_selection.json", "w") as fh:
        json.dump(selection_payload, fh, indent=2)
        fh.write("\n")
    print(f"saved selected models and metrics under {ROOT}")


if __name__ == "__main__":
    main()
