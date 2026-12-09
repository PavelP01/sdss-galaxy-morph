"""Extract the fixed handcrafted image features from the sample JPEGs.

Step 2 of spec v3.0, section 5. The output contains only ``objid`` and
numeric features; labels and source metadata remain in data/raw/sample.csv.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

GLCM_PROPERTIES = ("contrast", "correlation", "energy", "homogeneity")


def load_config() -> dict:
    with open(ROOT / "config" / "config.yaml") as fh:
        return yaml.safe_load(fh)


def extract_image_features(gray: np.ndarray, cfg: dict) -> dict[str, float]:
    """Return the closed feature list for one uint8 grayscale image."""
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("expected a non-empty 2-D grayscale image")
    if gray.dtype != np.uint8:
        raise TypeError("GLCM requires a uint8 grayscale image")

    features: dict[str, float] = {}

    lbp_cfg = cfg["lbp"]
    lbp = local_binary_pattern(
        gray,
        P=int(lbp_cfg["points"]),
        R=float(lbp_cfg["radius"]),
        method=lbp_cfg["method"],
    )
    n_lbp_bins = int(lbp_cfg["points"]) + 2
    lbp_hist = np.histogram(lbp, bins=np.arange(n_lbp_bins + 1))[0]
    lbp_hist = lbp_hist.astype(float) / lbp_hist.sum()
    for i, value in enumerate(lbp_hist):
        features[f"lbp_uniform_{i}"] = float(value)

    glcm_cfg = cfg["glcm"]
    distances = [int(value) for value in glcm_cfg["distances"]]
    angles_deg = [int(value) for value in glcm_cfg["angles_degrees"]]
    glcm = graycomatrix(
        gray,
        distances=distances,
        angles=np.deg2rad(angles_deg),
        levels=256,
        symmetric=True,
        normed=True,
    )
    for prop in GLCM_PROPERTIES:
        values = graycoprops(glcm, prop)
        for d_index, distance in enumerate(distances):
            for a_index, angle in enumerate(angles_deg):
                features[f"glcm_{prop}_d{distance}_a{angle}"] = float(
                    values[d_index, a_index]
                )

    hu = cv2.HuMoments(cv2.moments(gray)).ravel()
    for i, value in enumerate(hu, 1):
        features[f"hu_{i}"] = float(value)

    brightness_cfg = cfg["brightness"]
    n_bins = int(brightness_cfg["histogram_bins"])
    histogram = np.histogram(gray, bins=n_bins, range=(0, 256))[0]
    histogram = histogram.astype(float) / histogram.sum()
    for i, value in enumerate(histogram):
        features[f"brightness_hist_{i:02d}"] = float(value)
    for quantile in brightness_cfg["quantiles"]:
        value = np.percentile(gray, float(quantile))
        features[f"brightness_q{int(quantile):02d}"] = float(value)

    if not np.all(np.isfinite(list(features.values()))):
        raise ValueError("non-finite image feature")
    return features


def build_feature_table(sample: pd.DataFrame, image_dir: Path, cfg: dict) -> pd.DataFrame:
    rows = []
    expected_size = (int(cfg["data"]["img"]["height"]),
                     int(cfg["data"]["img"]["width"]))
    for index, row in enumerate(sample.itertuples(), 1):
        path = image_dir / f"{row.objid}.jpg"
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"cannot read JPEG: {path}")
        if gray.shape != expected_size:
            raise ValueError(f"unexpected image shape {gray.shape} for {path}")
        features = extract_image_features(gray, cfg["features"]["image"])
        rows.append({"objid": int(row.objid), **features})
        if index % 100 == 0:
            print(f"extracted image features: {index}/{len(sample)}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    sample = pd.read_csv(RAW / "sample.csv")
    features = build_feature_table(sample, RAW / "img", cfg)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    output = PROCESSED / "features_cv.csv"
    features.to_csv(output, index=False)
    print(f"wrote {output}: {len(features)} rows, "
          f"{len(features.columns) - 1} features")


if __name__ == "__main__":
    main()
