"""Deterministic demo artifacts and Streamlit smoke tests for step 4."""

import json
import os
import subprocess
import sys
from collections import Counter

import pandas as pd
from streamlit.testing.v1 import AppTest

from conftest import ROOT
from src.make_demo import PREDICTION_COLUMNS, select_demo_examples
from src.train import load_config

PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"


def test_demo_examples_match_persisted_test_predictions() -> None:
    cfg = load_config()
    classes = cfg["project"]["classes"]
    per_class = int(cfg["demo"]["examples_per_class"])
    predictions = pd.read_csv(METRICS / "test_predictions.csv")
    with open(PROCESSED / "demo_examples.json") as fh:
        payload = json.load(fh)

    examples = payload["examples"]
    assert examples == select_demo_examples(predictions, classes, per_class)
    assert Counter(row["true"] for row in examples) == {
        class_name: per_class for class_name in classes
    }
    assert len({row["objid"] for row in examples}) == len(examples)
    for example in examples:
        row = predictions.loc[predictions["objid"] == example["objid"]]
        assert len(row) == 1
        assert example == {
            column: row.iloc[0][column].item()
            if hasattr(row.iloc[0][column], "item")
            else row.iloc[0][column]
            for column in PREDICTION_COLUMNS
        }


def test_showcase_figures_exist() -> None:
    for filename in (
        "prediction_gallery.png",
        "disagreements.png",
        "spectrum_examples.png",
    ):
        assert (FIGURES / filename).stat().st_size > 1000


def test_streamlit_script_runs_without_repository_on_pythonpath() -> None:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / "app" / "streamlit_app.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_streamlit_loads_preloaded_example_and_models() -> None:
    with open(PROCESSED / "demo_examples.json") as fh:
        first = json.load(fh)["examples"][0]
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run(timeout=60)

    assert not app.exception
    assert not app.warning
    assert len(app.selectbox) == 1
    assert [metric.value for metric in app.metric] == [
        first["true"],
        first["pred_image"],
        first["pred_spectrum"],
    ]
