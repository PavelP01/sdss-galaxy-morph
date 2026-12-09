"""Generate the step-3 track comparison tables, figures, and report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
REPORT = ROOT / "reports" / "comparison.md"
TRACK_LABELS = {"image": "Image", "spectrum": "Spectrum"}


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def largest_errors(matrix: pd.DataFrame) -> str:
    errors = matrix.copy()
    for class_name in errors.index:
        if class_name in errors.columns:
            errors.loc[class_name, class_name] = 0
    pairs = [
        (str(true), str(pred), int(errors.loc[true, pred]))
        for true in errors.index
        for pred in errors.columns
        if errors.loc[true, pred] > 0
    ]
    pairs.sort(key=lambda item: item[2], reverse=True)
    if not pairs:
        return "no test-set misclassifications"
    return ", ".join(
        f"{true} -> {pred}: {count}" for true, pred, count in pairs[:3]
    )


def save_track_comparison(comparison: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = range(len(comparison))
    width = 0.34
    ax.bar(
        [value - width / 2 for value in x],
        comparison["f1_macro"],
        width,
        label="F1-macro",
    )
    ax.bar(
        [value + width / 2 for value in x],
        comparison["f1_weighted"],
        width,
        label="F1-weighted",
    )
    ax.set(
        xticks=list(x),
        xticklabels=[TRACK_LABELS[track] for track in comparison["track"]],
        ylabel="Score",
        ylim=(0.0, 1.0),
        title="Selected models on the held-out test set",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "track_comparison.png", dpi=180)
    plt.close(fig)


def save_per_class_heatmap(per_class: pd.DataFrame, classes: list[str]) -> None:
    pivot = per_class.pivot(index="track", columns="class", values="f1")
    pivot = pivot.reindex(index=["image", "spectrum"], columns=classes)
    pivot.index = [TRACK_LABELS[track] for track in pivot.index]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        vmin=0.0,
        vmax=1.0,
        cmap="YlGnBu",
        cbar_kws={"label": "F1"},
        ax=ax,
    )
    ax.set(xlabel="True class", ylabel="Track", title="Per-class F1 on test")
    fig.tight_layout()
    fig.savefig(FIGURES / "per_class_f1_heatmap.png", dpi=180)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    with open(METRICS / "model_selection.json") as fh:
        selection = json.load(fh)
    test_metrics = pd.read_csv(METRICS / "test_metrics.csv")
    all_per_class = pd.read_csv(METRICS / "per_class_metrics.csv")
    predictions = pd.read_csv(METRICS / "test_predictions.csv")
    classes = selection["classes"]

    comparison_rows = []
    selected_per_class = []
    for track in ("image", "spectrum"):
        model_name = selection["tracks"][track]["model"]
        metric = test_metrics.query(
            "track == @track and model == @model_name"
        ).iloc[0]
        comparison_rows.append(
            {
                "track": track,
                "model": model_name,
                "accuracy": float(metric["accuracy"]),
                "f1_macro": float(metric["f1_macro"]),
                "f1_weighted": float(metric["f1_weighted"]),
                "validation_f1_macro": selection["tracks"][track][
                    "validation_f1_macro"
                ],
            }
        )
        rows = all_per_class.query(
            "track == @track and model == @model_name and split == 'test'"
        ).copy()
        selected_per_class.append(rows)
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(METRICS / "comparison.csv", index=False)
    per_class = pd.concat(selected_per_class, ignore_index=True)
    save_track_comparison(comparison)
    save_per_class_heatmap(per_class, classes)

    image = comparison.iloc[0]
    spectrum = comparison.iloc[1]
    winner = image if image["f1_macro"] >= spectrum["f1_macro"] else spectrum
    loser = spectrum if winner is image else image
    difference = abs(float(image["f1_macro"] - spectrum["f1_macro"]))
    disagreement = predictions["pred_image"] != predictions["pred_spectrum"]
    image_correct = predictions["pred_image"] == predictions["true"]
    spectrum_correct = predictions["pred_spectrum"] == predictions["true"]
    disagreement_counts = {
        "image_only": int((disagreement & image_correct).sum()),
        "spectrum_only": int((disagreement & spectrum_correct).sum()),
        "neither": int((disagreement & ~image_correct & ~spectrum_correct).sum()),
    }

    metric_table = markdown_table(
        ["Track", "Selected model", "Validation F1-macro", "Test accuracy",
         "Test F1-macro", "Test F1-weighted"],
        [
            [
                TRACK_LABELS[row["track"]],
                selection["tracks"][row["track"]]["model_label"],
                f"{row['validation_f1_macro']:.4f}",
                f"{row['accuracy']:.4f}",
                f"{row['f1_macro']:.4f}",
                f"{row['f1_weighted']:.4f}",
            ]
            for _, row in comparison.iterrows()
        ],
    )
    class_pivot = per_class.pivot(index="track", columns="class", values="f1")
    class_table = markdown_table(
        ["Track", *classes],
        [
            [TRACK_LABELS[track], *[f"{class_pivot.loc[track, cls]:.4f}" for cls in classes]]
            for track in ("image", "spectrum")
        ],
    )

    error_sections = []
    for track in ("image", "spectrum"):
        model_name = selection["tracks"][track]["model"]
        stem = f"{track}_{model_name}_test_confusion"
        matrix = pd.read_csv(METRICS / f"{stem}.csv", index_col=0)
        weakest = class_pivot.loc[track].astype(float).idxmin()
        error_sections.append(
            f"- **{TRACK_LABELS[track]}:** largest error groups — "
            f"{largest_errors(matrix)}. The lowest per-class F1 is "
            f"{weakest} ({class_pivot.loc[track, weakest]:.4f}). "
            f"[Confusion matrix](figures/{stem}.png)."
        )

    report = f"""# Image versus spectrum baselines

## Experimental setup

The 600 objects are divided into 420 train, 90 validation, and 90 test
objects with a two-stage stratified split (`seed = 42`). Each model is fit on
train only. Selection uses validation F1-macro; the test metrics below are
reported only for the held-out test set. SVC pipelines include
`StandardScaler`. SVC and Random Forest use `class_weight = 'balanced'`;
other estimator hyperparameters remain at their sklearn defaults. No HPO is
performed.

{metric_table}

![Test-set track comparison](figures/track_comparison.png)

## Per-class results

{class_table}

![Per-class F1 heatmap](figures/per_class_f1_heatmap.png)

## Error analysis

{chr(10).join(error_sections)}
- The two tracks disagree on **{int(disagreement.sum())}/{len(predictions)}**
  test objects ({disagreement.mean():.1%}). Among these disagreements, only
  the image track is correct for {disagreement_counts['image_only']}, only
  the spectrum track for {disagreement_counts['spectrum_only']}, and neither
  for {disagreement_counts['neither']}.
- **{TRACK_LABELS[winner['track']]}** has the higher test F1-macro by
  **{difference:.4f}** over {TRACK_LABELS[loser['track']].lower()}. This is
  an observational result on one 90-object test set, without significance
  testing or feature ablation. Dn4000 and emission-line strengths are
  physically plausible links between spectra and morphology, but these
  baselines alone do not establish which features cause the difference.

## Reproduce

```bash
python src/train.py
python src/compare.py
```

All candidate metrics and 4x4 confusion matrices are in `reports/metrics/`
and `reports/figures/`. The selected pipelines are `models/image.joblib` and
`models/spectrum.joblib`; per-object test predictions are in
`reports/metrics/test_predictions.csv`.
"""
    REPORT.write_text(report)
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
