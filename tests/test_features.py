"""Feature schema, leakage, and preprocessing tests (spec v3.0, section 9)."""

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from src.make_features_cv import extract_image_features, load_config
from src.make_features_spectra import (
    extract_spectrum_features,
    make_rest_grid,
    resample_rest_frame,
)

PROCESSED = ROOT / "data" / "processed"
FEATURE_FILES = {
    "features_cv.csv": 70,
    "features_spectra.csv": 20,
}
FORBIDDEN_COLUMNS = {
    "label", "ra", "dec", "z", "plate", "mjd", "fiber", "run2d",
    "sn_median", "p_smooth", "p_features", "p_edgeon", "p_spiral",
    "p_odd", "p_irregular",
}


@pytest.mark.parametrize("filename,n_features", FEATURE_FILES.items())
def test_feature_schema_and_values(
    sample: pd.DataFrame, filename: str, n_features: int
) -> None:
    features = pd.read_csv(PROCESSED / filename)
    assert features.columns[0] == "objid"
    assert len(features.columns) == n_features + 1
    assert len(features) == len(sample)
    assert features["objid"].is_unique
    assert set(features["objid"]) == set(sample["objid"])
    values = features.drop(columns="objid").to_numpy(dtype=float)
    assert np.isfinite(values).all()


@pytest.mark.parametrize("filename", FEATURE_FILES)
def test_no_metadata_or_label_leakage(filename: str) -> None:
    features = pd.read_csv(PROCESSED / filename, nrows=1)
    assert not FORBIDDEN_COLUMNS.intersection(features.columns)
    assert not any(column.startswith("p_") for column in features.columns)


def test_image_feature_list_is_finite_and_complete() -> None:
    cfg = load_config()
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    features = extract_image_features(gray, cfg["features"]["image"])
    assert len(features) == 70
    assert np.isfinite(list(features.values())).all()
    lbp_sum = sum(value for name, value in features.items()
                  if name.startswith("lbp_"))
    brightness_sum = sum(value for name, value in features.items()
                         if name.startswith("brightness_hist_"))
    assert lbp_sum == pytest.approx(1.0)
    assert brightness_sum == pytest.approx(1.0)


def test_rest_grid_and_constant_spectrum_normalization() -> None:
    cfg = load_config()["spectra"]
    grid = make_rest_grid(cfg)
    assert grid[0] == 3750.0
    assert grid[-1] == 7500.0
    assert np.all(np.diff(grid) == 1.0)

    redshift = 0.1
    rest_wavelength = np.linspace(3700.0, 7600.0, 1000)
    loglam = np.log10(rest_wavelength * (1.0 + redshift))
    flux = np.full(loglam.shape, 5.0)
    ivar = np.ones_like(flux)
    flux[10] = np.nan
    resampled = resample_rest_frame(flux, loglam, ivar, redshift, grid)
    assert resampled.shape == grid.shape
    assert np.allclose(resampled, 1.0)
    assert np.isfinite(resampled).all()


def test_rest_frame_pads_uncovered_edges_with_nearest_value() -> None:
    grid = np.arange(3750.0, 7501.0, 1.0)
    rest_wavelength = np.linspace(4000.0, 7000.0, 100)
    loglam = np.log10(rest_wavelength)
    flux = np.linspace(2.0, 4.0, len(loglam))
    resampled = resample_rest_frame(
        flux, loglam, np.ones_like(loglam), 0.0, grid
    )
    assert np.allclose(resampled[grid < 4000.0], 2.0 / 3.0)
    assert np.allclose(resampled[grid > 7000.0], 4.0 / 3.0)
    assert np.isfinite(resampled).all()


def test_spectrum_feature_list_is_finite_and_complete() -> None:
    cfg = load_config()["spectra"]
    grid = make_rest_grid(cfg)
    flux = 2.0 + np.sin(grid / 200.0) + 0.1 * np.cos(grid / 37.0)
    features = extract_spectrum_features(grid, flux, cfg)
    assert len(features) == 20
    assert np.isfinite(list(features.values())).all()
    blue = flux[(grid >= 3850.0) & (grid <= 3950.0)].mean()
    red = flux[(grid >= 4000.0) & (grid <= 4100.0)].mean()
    assert features["dn4000"] == pytest.approx(red / blue)
