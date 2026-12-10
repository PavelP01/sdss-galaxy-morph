"""Build deterministic Streamlit examples and step-4 showcase figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.make_features_spectra import load_config, make_rest_grid, resample_rest_frame

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
PREDICTION_COLUMNS = ["objid", "true", "pred_image", "pred_spectrum"]


def select_demo_examples(
    predictions: pd.DataFrame, classes: list[str], per_class: int = 3
) -> list[dict]:
    """Take the first test objects per class in their persisted split order."""
    if list(predictions.columns) != PREDICTION_COLUMNS:
        raise ValueError("unexpected test prediction schema")
    if predictions["objid"].duplicated().any():
        raise ValueError("test prediction objid values must be unique")
    if per_class < 1:
        raise ValueError("per_class must be positive")

    examples = []
    for class_name in classes:
        rows = predictions.loc[predictions["true"] == class_name].head(per_class)
        for row in rows.itertuples(index=False):
            examples.append(
                {
                    "objid": int(row.objid),
                    "true": str(row.true),
                    "pred_image": str(row.pred_image),
                    "pred_spectrum": str(row.pred_spectrum),
                }
            )
    if not examples:
        raise ValueError("no demo examples selected")
    return examples


def load_rest_spectrum(
    objid: int, metadata: pd.DataFrame, grid: np.ndarray, spectra_cfg: dict
) -> np.ndarray:
    row = metadata.loc[objid]
    with fits.open(RAW / "spectra" / f"{objid}.fits", memmap=False) as hdul:
        coadd = hdul["COADD"].data
        return resample_rest_frame(
            coadd["flux"],
            coadd["loglam"],
            coadd["ivar"],
            float(row["z"]),
            grid,
            edge_policy=spectra_cfg["edge_policy"],
        )


def save_spectrum_examples(
    examples: list[dict],
    classes: list[str],
    metadata: pd.DataFrame,
    spectra_cfg: dict,
) -> None:
    grid = make_rest_grid(spectra_cfg)
    by_class = {example["true"]: example for example in examples}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, class_name in zip(axes.flat, classes, strict=True):
        example = by_class[class_name]
        objid = example["objid"]
        flux = load_rest_spectrum(objid, metadata, grid, spectra_cfg)
        ax.plot(grid, flux, color="#245b8a", linewidth=0.65)
        ax.set_title(f"{class_name} · objid {objid}")
        ax.set_ylabel("Median-normalized flux")
        ax.grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel("Rest-frame wavelength (Å)")
    fig.suptitle("Rest-frame SDSS spectra: one test example per class")
    fig.tight_layout()
    fig.savefig(FIGURES / "spectrum_examples.png", dpi=180)
    plt.close(fig)


def _show_image(ax: plt.Axes, objid: int) -> None:
    image = plt.imread(RAW / "img" / f"{objid}.jpg")
    ax.imshow(image)
    ax.axis("off")


def save_prediction_gallery(examples: list[dict], classes: list[str]) -> None:
    n_columns = max(
        sum(example["true"] == class_name for example in examples)
        for class_name in classes
    )
    fig, axes = plt.subplots(
        len(classes), n_columns, figsize=(4 * n_columns, 4.1 * len(classes)),
        squeeze=False,
    )
    for row_index, class_name in enumerate(classes):
        class_examples = [
            example for example in examples if example["true"] == class_name
        ]
        for column_index, ax in enumerate(axes[row_index]):
            if column_index >= len(class_examples):
                ax.axis("off")
                continue
            example = class_examples[column_index]
            _show_image(ax, example["objid"])
            ax.set_title(
                f"{class_name} · {example['objid']}\nTrue: {example['true']}",
                fontsize=11,
                pad=42,
            )
            for y, track, prediction in (
                (1.105, "Image", example["pred_image"]),
                (1.035, "Spectrum", example["pred_spectrum"]),
            ):
                color = "#187a3c" if prediction == example["true"] else "#ba2d2d"
                ax.text(
                    0.5,
                    y,
                    f"{track}: {prediction}",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    color=color,
                    fontsize=11,
                    fontweight="bold",
                )
    fig.suptitle("Held-out test predictions (green = correct, red = error)", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIGURES / "prediction_gallery.png", dpi=180)
    plt.close(fig)


def disagreement_explanation(row: pd.Series) -> str:
    if row["pred_image"] == row["true"]:
        return f"Image recovers {row['true']}; spectrum favors {row['pred_spectrum']}."
    if row["pred_spectrum"] == row["true"]:
        return f"Spectrum recovers {row['true']}; image favors {row['pred_image']}."
    return (
        f"Both miss {row['true']}: image favors {row['pred_image']}, "
        f"spectrum favors {row['pred_spectrum']}."
    )


def save_disagreements(predictions: pd.DataFrame, n_panels: int) -> None:
    if not 2 <= n_panels <= 3:
        raise ValueError("the spec requires two or three disagreement panels")
    rows = predictions.loc[
        predictions["pred_image"] != predictions["pred_spectrum"]
    ].head(n_panels)
    if len(rows) < n_panels:
        raise ValueError("not enough track disagreements for the requested panels")

    fig, axes = plt.subplots(1, len(rows), figsize=(5 * len(rows), 5.8))
    for ax, (_, row) in zip(np.atleast_1d(axes), rows.iterrows(), strict=True):
        objid = int(row["objid"])
        _show_image(ax, objid)
        ax.set_title(f"objid {objid}\nTrue: {row['true']}", fontsize=12, pad=12)
        ax.text(
            0.5,
            -0.08,
            disagreement_explanation(row),
            transform=ax.transAxes,
            ha="center",
            va="top",
            wrap=True,
            fontsize=11,
        )
    fig.suptitle("Where image- and spectrum-based models disagree", fontsize=16)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(FIGURES / "disagreements.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    classes = list(cfg["project"]["classes"])
    examples_per_class = int(cfg["demo"]["examples_per_class"])
    disagreement_panels = int(cfg["demo"]["disagreement_panels"])
    predictions = pd.read_csv(METRICS / "test_predictions.csv")
    examples = select_demo_examples(predictions, classes, examples_per_class)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    payload = {
        "source": "reports/metrics/test_predictions.csv",
        "selection": (
            f"first {examples_per_class} objects per true class "
            "in persisted test order"
        ),
        "examples": examples,
    }
    with open(PROCESSED / "demo_examples.json", "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    sample = pd.read_csv(RAW / "sample.csv").set_index("objid")
    save_spectrum_examples(examples, classes, sample, cfg["spectra"])
    save_prediction_gallery(examples, classes)
    save_disagreements(predictions, disagreement_panels)
    print(f"wrote {len(examples)} demo examples and three showcase figures")


if __name__ == "__main__":
    main()
