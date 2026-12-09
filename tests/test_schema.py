"""Schema and file-consistency tests for the built sample.

Covers the v0.1-data milestone of spec v3.0 (section 9). Feature leakage
tests are in test_features.py; split and model tests are in test_training.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from conftest import RAW

CLASSES = {"E", "S", "Edge", "Irr"}
REQUIRED_COLUMNS = {
    "objid": "int64",
    "ra": "float64",
    "dec": "float64",
    "z": "float64",
    "label": "object",
    "plate": "int64",
    "mjd": "int64",
    "fiber": "int64",
    "run2d": "object",
    "sn_median": "float64",
    "p_smooth": "float64",
    "p_features": "float64",
    "p_edgeon": "float64",
    "p_spiral": "float64",
    "p_odd": "float64",
    "p_irregular": "float64",
}
VOTE_COLUMNS = ["p_smooth", "p_features", "p_edgeon", "p_spiral",
                "p_odd", "p_irregular"]


def test_required_columns_and_types(sample: pd.DataFrame) -> None:
    missing = set(REQUIRED_COLUMNS) - set(sample.columns)
    assert not missing, f"missing columns: {missing}"
    for col, kind in REQUIRED_COLUMNS.items():
        dtype = str(sample[col].dtype)
        # pandas 3 reads strings with the dedicated 'str' dtype
        if kind == "object":
            assert dtype in ("object", "str"), (col, dtype)
        else:
            assert dtype == kind, (col, dtype)


def test_labels_valid_and_complete(sample: pd.DataFrame) -> None:
    assert set(sample["label"].unique()) <= CLASSES
    for cls in CLASSES:
        assert (sample["label"] == cls).sum() > 0, f"class {cls} absent"


def test_objid_unique(sample: pd.DataFrame) -> None:
    assert sample["objid"].is_unique


def test_coordinates_sane(sample: pd.DataFrame) -> None:
    assert sample["ra"].between(0.0, 360.0).all()
    assert sample["dec"].between(-90.0, 90.0).all()


def test_quality_cuts_respected(sample: pd.DataFrame) -> None:
    # mirrors config/config.yaml (z_min, z_max, sn_median_min)
    assert sample["z"].between(0.005, 0.2).all()
    assert (sample["sn_median"] >= 5.0).all()


def test_vote_fractions_plausible(sample: pd.DataFrame) -> None:
    # GZ2 debiased fractions can drift slightly outside [0, 1]
    for col in VOTE_COLUMNS:
        assert sample[col].between(-0.05, 1.05).all(), col


def _objid_files(sample: pd.DataFrame) -> list[tuple[int, Path, Path]]:
    return [
        (int(row.objid), RAW / "img" / f"{row.objid}.jpg",
         RAW / "spectra" / f"{row.objid}.fits")
        for row in sample.itertuples()
    ]


def test_files_exist(sample: pd.DataFrame) -> None:
    missing = [
        (objid, str(p))
        for objid, img, spec in _objid_files(sample)
        for p in (img, spec)
        if not p.exists()
    ]
    assert not missing[:5], f"{len(missing)} files missing, e.g. {missing[:5]}"


def test_image_magic_and_size(sample: pd.DataFrame) -> None:
    bad = []
    for objid, img, _ in _objid_files(sample):
        data = img.read_bytes()
        if not data.startswith(b"\xff\xd8") or len(data) < 2000:
            bad.append(objid)
    assert not bad[:5], f"{len(bad)} suspicious JPEGs, e.g. {bad[:5]}"


def test_fits_magic_and_structure(sample: pd.DataFrame) -> None:
    bad = []
    for objid, _, spec in _objid_files(sample)[:50]:  # structure spot-check
        try:
            with fits.open(spec) as hdul:
                data = hdul["COADD"].data
                names = data.names
                flux = np.asarray(data["flux"], dtype=float)
                loglam = np.asarray(data["loglam"], dtype=float)
            if not {"flux", "loglam"} <= set(names):
                bad.append((objid, "columns"))
            elif not (np.all(np.isfinite(flux)) and np.all(np.isfinite(loglam))):
                bad.append((objid, "non-finite"))
            elif not (np.all(np.diff(loglam) > 0)):
                bad.append((objid, "loglam not increasing"))
        except Exception as exc:  # noqa: BLE001
            bad.append((objid, type(exc).__name__))
    assert not bad, f"bad FITS: {bad[:5]}"
