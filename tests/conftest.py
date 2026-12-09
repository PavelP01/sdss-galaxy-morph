"""Shared paths for the test suite (spec v3.0, section 9)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data" / "raw"
SAMPLE_CSV = RAW / "sample.csv"


@pytest.fixture(scope="session")
def sample() -> pd.DataFrame:
    if not SAMPLE_CSV.exists():
        pytest.skip("data/raw/sample.csv not built yet (run src/build_sample.py)")
    return pd.read_csv(SAMPLE_CSV, dtype={"run2d": str})
