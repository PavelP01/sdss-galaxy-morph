"""Preloaded held-out examples for the image-versus-spectrum demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.make_features_spectra import make_rest_grid, resample_rest_frame
from src.train import FEATURE_FILES, load_config

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "reports" / "metrics"


@st.cache_data
def load_demo_examples() -> list[dict]:
    with open(PROCESSED / "demo_examples.json") as fh:
        return json.load(fh)["examples"]


@st.cache_data
def load_metadata() -> pd.DataFrame:
    return pd.read_csv(RAW / "sample.csv").set_index("objid")


@st.cache_data
def load_feature_tables() -> dict[str, pd.DataFrame]:
    return {
        track: pd.read_csv(PROCESSED / filename).set_index("objid")
        for track, filename in FEATURE_FILES.items()
    }


@st.cache_data
def load_selection() -> dict:
    with open(METRICS / "model_selection.json") as fh:
        return json.load(fh)


@st.cache_resource
def load_models(selection: dict) -> dict[str, object]:
    return {
        track: joblib.load(ROOT / selection["tracks"][track]["model_path"])
        for track in ("image", "spectrum")
    }


@st.cache_data
def load_spectrum(objid: int) -> tuple[object, object]:
    cfg = load_config()["spectra"]
    grid = make_rest_grid(cfg)
    redshift = float(load_metadata().loc[objid, "z"])
    with fits.open(RAW / "spectra" / f"{objid}.fits", memmap=False) as hdul:
        coadd = hdul["COADD"].data
        flux = resample_rest_frame(
            coadd["flux"],
            coadd["loglam"],
            coadd["ivar"],
            redshift,
            grid,
            edge_policy=cfg["edge_policy"],
        )
    return grid, flux


def main() -> None:
    st.set_page_config(page_title="Galaxy morphology demo", layout="wide")
    st.title("Galaxy morphology: images versus spectra")
    st.write(
        "Compare two independent classifiers on preloaded objects from the "
        "held-out test set. One model sees only handcrafted image features; "
        "the other sees only engineered spectrum features."
    )

    examples = load_demo_examples()
    example = st.selectbox(
        "Held-out test example",
        options=examples,
        format_func=lambda item: (
            f"{item['true']} · objid {item['objid']} · "
            f"image {item['pred_image']} / spectrum {item['pred_spectrum']}"
        ),
    )
    objid = int(example["objid"])
    selection = load_selection()
    models = load_models(selection)
    feature_tables = load_feature_tables()
    predictions = {
        track: str(model.predict(feature_tables[track].loc[[objid]])[0])
        for track, model in models.items()
    }

    st.subheader("Model predictions")
    true_column, image_column, spectrum_column = st.columns(3)
    true_column.metric("True Galaxy Zoo 2 class", example["true"])
    image_column.metric("Image-based prediction", predictions["image"])
    image_column.caption(selection["tracks"]["image"]["model_label"])
    spectrum_column.metric("Spectrum-based prediction", predictions["spectrum"])
    spectrum_column.caption(selection["tracks"]["spectrum"]["model_label"])

    for track in ("image", "spectrum"):
        if predictions[track] != example[f"pred_{track}"]:
            st.warning(
                f"The current {track} model prediction differs from the saved "
                "test artifact. Regenerate the demo artifacts after retraining."
            )

    image_column, plot_column = st.columns([1, 2])
    with image_column:
        st.subheader("SDSS image")
        st.image(str(RAW / "img" / f"{objid}.jpg"), width=300)
        st.caption("150 × 150 pixel DR16 JPEG cutout")
    with plot_column:
        st.subheader("Rest-frame SDSS spectrum")
        grid, flux = load_spectrum(objid)
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(grid, flux, color="#245b8a", linewidth=0.65)
        ax.set(
            xlabel="Rest-frame wavelength (Å)",
            ylabel="Median-normalized flux",
            title=f"objid {objid}",
        )
        ax.grid(alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "Redshift is used only to transform the spectrum to the rest frame; "
        "it is not a model feature. No custom uploads or non-test objects are available."
    )


main()
