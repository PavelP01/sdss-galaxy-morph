"""Resample SDSS spectra to rest frame and extract engineered features.

Step 2 of spec v3.0, section 6. Redshift is used only for the rest-frame
transformation and is never written to the feature matrix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from astropy.io import fits
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def load_config() -> dict:
    with open(ROOT / "config" / "config.yaml") as fh:
        return yaml.safe_load(fh)


def make_rest_grid(cfg: dict) -> np.ndarray:
    start, stop = (float(value) for value in cfg["rest_grid_angstrom"])
    step = float(cfg["rest_grid_step"])
    if step <= 0 or stop <= start:
        raise ValueError("invalid rest-frame grid")
    return np.arange(start, stop + step / 2, step, dtype=float)


def resample_rest_frame(
    flux: np.ndarray,
    loglam: np.ndarray,
    ivar: np.ndarray,
    redshift: float,
    grid: np.ndarray,
    edge_policy: str = "nearest",
) -> np.ndarray:
    """Normalize finite COADD pixels and interpolate them onto ``grid``."""
    flux = np.asarray(flux, dtype=float).ravel()
    loglam = np.asarray(loglam, dtype=float).ravel()
    ivar = np.asarray(ivar, dtype=float).ravel()
    grid = np.asarray(grid, dtype=float)
    if not (flux.shape == loglam.shape == ivar.shape) or flux.size < 2:
        raise ValueError("COADD arrays must have equal shapes and >= 2 pixels")
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError("rest-frame grid must be strictly increasing")
    if not np.isfinite(redshift) or redshift <= -1:
        raise ValueError("redshift must be finite and greater than -1")
    if edge_policy != "nearest":
        raise ValueError(f"unsupported edge policy: {edge_policy}")

    valid = np.isfinite(flux) & np.isfinite(loglam) & np.isfinite(ivar)
    if valid.sum() < 2:
        raise ValueError("fewer than two finite COADD pixels")
    flux, loglam = flux[valid], loglam[valid]
    rest_wavelength = np.power(10.0, loglam) / (1.0 + redshift)
    if not np.all(np.diff(rest_wavelength) > 0):
        raise ValueError("COADD wavelengths must be strictly increasing")
    median = np.median(flux)
    if not np.isfinite(median) or np.isclose(median, 0.0):
        raise ValueError("cannot normalize spectrum by a zero median")
    normalized = flux / median
    resampled = np.interp(grid, rest_wavelength, normalized)
    if not np.all(np.isfinite(resampled)):
        raise ValueError("non-finite resampled flux")
    return resampled


def _band_values(grid: np.ndarray, flux: np.ndarray, limits: list[float]) -> np.ndarray:
    mask = (grid >= limits[0]) & (grid <= limits[1])
    if not mask.any():
        raise ValueError(f"no grid points in band {limits}")
    return flux[mask]


def _band_mean(grid: np.ndarray, flux: np.ndarray, limits: list[float]) -> float:
    return float(np.mean(_band_values(grid, flux, limits)))


def _ratio(numerator: float, denominator: float, name: str) -> float:
    if np.isclose(denominator, 0.0):
        raise ValueError(f"zero denominator for {name}")
    return float(numerator / denominator)


def extract_spectrum_features(
    grid: np.ndarray,
    flux: np.ndarray,
    cfg: dict,
) -> dict[str, float]:
    """Return the closed feature list for one rest-frame spectrum."""
    grid = np.asarray(grid, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if grid.shape != flux.shape or grid.ndim != 1:
        raise ValueError("grid and flux must be one-dimensional and aligned")

    features: dict[str, float] = {}
    for quantile in cfg["quantiles"]:
        features[f"flux_q{int(quantile):02d}"] = float(
            np.percentile(flux, float(quantile))
        )
    features["flux_std"] = float(np.std(flux))
    features["flux_skew"] = float(skew(flux))
    features["flux_kurtosis"] = float(kurtosis(flux))

    window_names = []
    window_means = []
    for window in cfg["continuum_windows"]:
        name = f"{int(window[0])}_{int(window[1])}"
        window_names.append(name)
        window_means.append(_band_mean(grid, flux, window))
    ratio_pairs = [(0, 1), (1, 2), (2, 3), (0, 3)]
    for left, right in ratio_pairs:
        name = f"continuum_{window_names[left]}_over_{window_names[right]}"
        features[name] = _ratio(window_means[left], window_means[right], name)

    blue = _band_mean(grid, flux, cfg["dn4000_blue_angstrom"])
    red = _band_mean(grid, flux, cfg["dn4000_red_angstrom"])
    features["dn4000"] = _ratio(red, blue, "dn4000")

    half_width = float(cfg["line_half_width_angstrom"])
    side_width = float(cfg["line_sideband_width_angstrom"])
    for name, center in cfg["emission_lines"].items():
        center = float(center)
        line = _band_mean(
            grid, flux, [center - half_width, center + half_width]
        )
        left = _band_values(
            grid, flux,
            [center - half_width - side_width, center - half_width],
        )
        right = _band_values(
            grid, flux,
            [center + half_width, center + half_width + side_width],
        )
        continuum = float(np.median(np.concatenate([left, right])))
        features[f"line_{name}_relative_flux"] = _ratio(
            line - continuum, abs(continuum), f"line {name} continuum"
        )

    if not np.all(np.isfinite(list(features.values()))):
        raise ValueError("non-finite spectrum feature")
    return features


def build_feature_table(sample: pd.DataFrame, spectra_dir: Path, cfg: dict) -> pd.DataFrame:
    grid = make_rest_grid(cfg["spectra"])
    rows = []
    for index, row in enumerate(sample.itertuples(), 1):
        path = spectra_dir / f"{row.objid}.fits"
        with fits.open(path, memmap=False) as hdul:
            coadd = hdul["COADD"].data
            flux = resample_rest_frame(
                coadd["flux"], coadd["loglam"], coadd["ivar"], row.z, grid,
                edge_policy=cfg["spectra"]["edge_policy"],
            )
        features = extract_spectrum_features(grid, flux, cfg["spectra"])
        rows.append({"objid": int(row.objid), **features})
        if index % 100 == 0:
            print(f"extracted spectrum features: {index}/{len(sample)}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    sample = pd.read_csv(RAW / "sample.csv")
    features = build_feature_table(sample, RAW / "spectra", cfg)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    output = PROCESSED / "features_spectra.csv"
    features.to_csv(output, index=False)
    print(f"wrote {output}: {len(features)} rows, "
          f"{len(features.columns) - 1} features")


if __name__ == "__main__":
    main()
