"""Split, model-selection, and persisted-prediction tests for step 3."""

import json

import joblib
import numpy as np
import pandas as pd

from conftest import ROOT
from src.train import FEATURE_FILES, TRACK_MODELS, load_config, load_track_data, make_split

PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"


def test_split_integrity_and_reproducibility(sample: pd.DataFrame) -> None:
    cfg = load_config()["project"]
    regenerated = make_split(sample, cfg)
    with open(PROCESSED / "split.json") as fh:
        saved = json.load(fh)
    assert regenerated == {name: saved[name] for name in ("train", "validation", "test")}
    assert make_split(sample, cfg) == regenerated

    expected_sizes = {"train": 420, "validation": 90, "test": 90}
    all_ids = []
    for name, expected_size in expected_sizes.items():
        objids = regenerated[name]
        assert len(objids) == expected_size
        assert len(set(objids)) == expected_size
        split_labels = sample.set_index("objid").loc[objids, "label"]
        assert set(split_labels) == set(cfg["classes"])
        all_ids.extend(objids)
    assert len(set(all_ids)) == len(sample)
    assert set(all_ids) == set(sample["objid"])


def test_selection_uses_best_validation_f1_macro() -> None:
    validation = pd.read_csv(METRICS / "validation_metrics.csv")
    with open(METRICS / "model_selection.json") as fh:
        selection = json.load(fh)
    assert selection["selection_split"] == "validation"
    assert selection["selection_metric"] == "f1_macro"
    for track in TRACK_MODELS:
        candidates = validation.query("track == @track")
        selected = selection["tracks"][track]
        assert selected["model"] in set(candidates["model"])
        assert selected["validation_f1_macro"] == candidates["f1_macro"].max()
        assert candidates.loc[candidates["f1_macro"].idxmax(), "model"] == selected["model"]


def test_saved_selected_models_reproduce_test_predictions(sample: pd.DataFrame) -> None:
    with open(PROCESSED / "split.json") as fh:
        split = json.load(fh)
    with open(METRICS / "model_selection.json") as fh:
        selection = json.load(fh)
    predictions = pd.read_csv(METRICS / "test_predictions.csv")
    assert list(predictions.columns) == ["objid", "true", "pred_image", "pred_spectrum"]
    assert predictions["objid"].tolist() == split["test"]
    assert predictions["objid"].is_unique

    for track, feature_file in FEATURE_FILES.items():
        data = load_track_data(sample, PROCESSED / feature_file)
        model_path = ROOT / selection["tracks"][track]["model_path"]
        model = joblib.load(model_path)
        actual = model.predict(data.loc[split["test"]].drop(columns="label"))
        np.testing.assert_array_equal(actual, predictions[f"pred_{track}"])


def test_all_candidate_confusion_matrices_exist() -> None:
    expected_counts = {"validation": 90, "test": 90}
    for track, model_names in TRACK_MODELS.items():
        for model_name in model_names:
            for split_name, expected_count in expected_counts.items():
                stem = f"{track}_{model_name}_{split_name}_confusion"
                matrix = pd.read_csv(METRICS / f"{stem}.csv", index_col=0)
                assert matrix.shape == (4, 4)
                assert matrix.to_numpy().sum() == expected_count
                assert (FIGURES / f"{stem}.png").stat().st_size > 1000
