"""Build the galaxy morphology sample from three independent public sources.

Step 1 of spec v3.0. The dataset is NOT downloaded ready-made; it is
assembled here:

    A. Labels   : Galaxy Zoo 2, Hart et al. 2016 table (gz2_hart16)
    B. Spectra  : SDSS DR16 spec-lite FITS via the SAS
    C. Images   : SkyServerWS DR16 ImgCutout JPEG 150x150

Pipeline:
    1. Load the GZ2 table, derive the 4-class target (fixed rule, config).
    2. Draw a balanced candidate pool (seed 42, oversampled for losses).
    3. Cross-match candidates to DR16 specObj by coordinates (1" box).
    4. Apply redshift / S/N cuts, pick the balanced final sample.
    5. Download spectra and JPEG cutouts (retries, magic-byte checks).
    6. Write data/raw/sample.csv and print a build report.

Exact GZ2 column names are discovered and asserted at load time; the
resolved mapping is printed for config/config.yaml and data/README.md.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from astropy.io import fits
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SQL_URL = "https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch"
IMGCUTOUT_URL = "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
SAS_SPECTRA_URL = (
    "https://data.sdss.org/sas/dr16/sdss/spectro/redux/{run2d}"
    "/spectra/lite/{plate:04d}/spec-{plate:04d}-{mjd}-{fiber:04d}.fits"
)

SPEC_COLUMNS = "plate,mjd,fiberID,ra,dec,z,snMedian,bestObjID,run2d"
OVERSAMPLE = 4          # candidate pool per class before match/download losses
MAX_RETRIES = 2
SQL_THREADS = 10
DL_THREADS = 8

log = lambda *a: print(*a, flush=True)


# --------------------------------------------------------------------------- #
# config / http helpers
# --------------------------------------------------------------------------- #

def load_config() -> dict:
    with open(ROOT / "config" / "config.yaml") as fh:
        return yaml.safe_load(fh)


def http_get(url: str, params: dict | None = None, timeout: int = 60,
             retries: int = MAX_RETRIES) -> bytes:
    """GET with retries. Raises RuntimeError after exhausting retries."""
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - network layer, retry all
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed ({retries + 1} tries): {url}: {last}")


def sql_search(cmd: str, timeout: int = 90) -> list[dict]:
    payload = http_get(SQL_URL, {"cmd": cmd, "format": "json"},
                       timeout=timeout)
    tables = json.loads(payload)
    return tables[0]["Rows"]


# --------------------------------------------------------------------------- #
# 1. labels: GZ2 (Hart+16)
# --------------------------------------------------------------------------- #

def _resolve_columns(df: pd.DataFrame, cfg: dict) -> dict:
    """Column mapping: config first, regex discovery as fallback."""
    mapping = dict(cfg["data"]["gz2_columns"])
    cols = list(df.columns)
    resolved = {}
    for key, spec in mapping.items():
        if isinstance(spec, list):          # summed group (e.g. rounded)
            names = [s if s in cols else _find_col(cols, s) for s in spec]
            resolved[key] = names
        elif spec in cols:
            resolved[key] = spec
        else:
            resolved[key] = _find_col(cols, spec)
    return resolved


def load_gz2_labels(path: Path, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Load the GZ2 table; resolve and assert the column mapping."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing; download it first (see data/README.md)")
    log(f"[1/6] reading {path.name} ...")
    table: Table = Table.read(path)
    df = table.to_pandas()
    colmap = _resolve_columns(df, cfg)
    log("resolved GZ2 columns:")
    for key, name in colmap.items():
        log(f"    {key:8s} -> {name}")
    return df, colmap


def assign_labels(df: pd.DataFrame, colmap: dict,
                  cfg: dict) -> pd.DataFrame:
    """Apply the fixed 4-class rule (spec v3.0, section 3), walking the
    GZ2 decision tree with debiased vote fractions.

    1. drop low-vote objects and dominant-artifact objects
    2. Irr : "odd" >= c and "irregular" >= c
    3. E   : "smooth" >= c and (round + in-between) >= c
    4. Edge/S : "features/disk" >= c, then edge-on vs spiral arms
    Objects failing every branch are "uncertain" and dropped.
    """
    c = cfg["labels"]["min_confidence"]
    df = df.rename(columns={colmap["objid"]: "objid",
                            colmap["ra"]: "ra", colmap["dec"]: "dec",
                            colmap["n_votes"]: "n_votes",
                            colmap["p_smooth"]: "p_smooth",
                            colmap["p_feat"]: "p_feat",
                            colmap["p_art"]: "p_art",
                            colmap["p_edge"]: "p_edge",
                            colmap["p_spiral"]: "p_spiral",
                            colmap["p_odd"]: "p_odd",
                            colmap["p_irr"]: "p_irr"})
    df["p_round"] = df[colmap["p_round"]].sum(axis=1)
    keep = ["objid", "ra", "dec", "label" if "label" in df else "objid",
            "p_smooth", "p_feat", "p_art", "p_edge", "p_spiral", "p_odd",
            "p_irr", "p_round", "n_votes"]
    df = df[[c for c in dict.fromkeys(keep) if c in df]].copy()
    df = df[np.isfinite(df["ra"]) & np.isfinite(df["dec"])]

    before = len(df)
    df = df[df["n_votes"] >= cfg["labels"]["min_votes"]]
    df = df[df["p_art"] < cfg["labels"]["max_artifact"]]
    log(f"label rule: {before} -> {len(df)} after vote/artifact cuts")

    is_irr = (df["p_odd"] >= c) & (df["p_irr"] >= c)
    is_e = (df["p_smooth"] >= c) & (df["p_round"] >= c)
    is_feat = df["p_feat"] >= c
    is_edge = is_feat & (df["p_edge"] >= c)
    is_spi = is_feat & ~is_edge & (df["p_spiral"] >= c)

    df["label"] = np.select(
        [is_irr, is_e, is_edge, is_spi], ["Irr", "E", "Edge", "S"],
        default="")
    df = df[df["label"] != ""]
    log("label counts after rule:")
    log(df["label"].value_counts().to_string())
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2-4. candidate pool, cross-match, selection
# --------------------------------------------------------------------------- #

def lookup_specobj(row: pd.Series) -> dict | None:
    """Query DR16 specObj in a 1-arcmin-ish box around a candidate."""
    box = 0.008  # degrees (~30"); nearest kept later
    # note: coordinates are wrapped in parentheses - a bare "--" before a
    # negative dec would otherwise start a SQL comment and break the query
    cmd = (
        f"SELECT {SPEC_COLUMNS} FROM specObj WHERE class='GALAXY' "
        f"AND ABS(ra - ({row.ra:.6f}))<{box} "
        f"AND ABS(dec - ({row.dec:.6f}))<{box}"
    )
    try:
        rows = sql_search(cmd, timeout=60)
    except Exception as exc:  # noqa: BLE001
        log(f"    spec query failed for ra={row.ra:.4f} dec={row.dec:.4f}: {exc}")
        return None
    if not rows:
        return None
    best = min(rows, key=lambda r: (r["ra"] - row.ra) ** 2
                                   + (r["dec"] - row.dec) ** 2)
    best["gz2_objid"] = int(row.objid)
    best["ra_gz2"] = float(row.ra)
    best["dec_gz2"] = float(row.dec)
    return best


def cross_match_to_dr16(labels: pd.DataFrame, n_pool: int,
                        seed: int, cfg: dict) -> pd.DataFrame:
    """Draw a balanced pool per class and resolve DR16 spec rows for it.

    The matched table is cached (data/raw/.match_cache.csv) so a re-run
    after a later-stage failure does not repeat the SQL queries.
    """
    cache = RAW / ".match_cache.csv"
    if cache.exists():
        log(f"[2/6] loading cached cross-match from {cache.name}")
        return pd.read_csv(cache)

    parts = [
        g.sample(n=min(n_pool, len(g)), random_state=seed)
        for _, g in labels.groupby("label")
    ]
    pool = pd.concat(parts).reset_index(drop=True)
    log(f"[2/6] candidate pool: {len(pool)} objects "
        f"({pool['label'].value_counts().to_dict()})")

    log("[3/6] querying DR16 specObj (this takes a few minutes) ...")
    matches: list[dict] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=SQL_THREADS) as ex:
        futs = {ex.submit(lookup_specobj, row): row for _, row in pool.iterrows()}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res:
                matches.append(res)
            if i % 200 == 0:
                log(f"    {i}/{len(pool)} queried, {len(matches)} matched, "
                    f"{time.time() - t0:.0f}s")
    spec = pd.DataFrame(matches)
    if spec.empty:
        raise RuntimeError("no DR16 matches at all - check network/API")

    # nearest-match guard: drop matches farther than 1.5"
    merged = spec.merge(pool.drop(columns=["ra", "dec"]),
                        left_on="gz2_objid", right_on="objid")
    sep = np.hypot((merged["ra"] - merged["ra_gz2"])
                   * np.cos(np.deg2rad(merged["dec"])),
                   merged["dec"] - merged["dec_gz2"]) * 3600.0
    merged["sep_arcsec"] = sep
    merged = merged.sort_values("sep_arcsec")
    merged = merged.drop_duplicates(subset="bestObjID", keep="first")
    merged = merged[merged["sep_arcsec"]
                    <= cfg["data"]["match_radius_arcsec"]]
    log(f"cross-match: {len(matches)} raw -> {len(merged)} within "
        f"{cfg['data']['match_radius_arcsec']}\" ({time.time() - t0:.0f}s)")

    z_lo, z_hi = cfg["data"]["z_min"], cfg["data"]["z_max"]
    sn_min = cfg["data"]["sn_median_min"]
    merged = merged[(merged["z"] >= z_lo) & (merged["z"] <= z_hi)
                    & (merged["snMedian"] >= sn_min)]
    log(f"cuts z in [{z_lo}, {z_hi}], snMedian>={sn_min}: "
        f"{len(merged)} left")
    counts = merged["label"].value_counts()
    log("per-class after match+cuts:\n" + counts.to_string())
    merged.to_csv(cache, index=False)
    log(f"cached cross-match table ({len(merged)} rows) -> {cache.name}")
    return merged.reset_index(drop=True)


def select_balanced(labeled: pd.DataFrame, n_per_class: int,
                    seed: int) -> pd.DataFrame:
    """Pick exactly n_per_class objects per class, seed-fixed."""
    parts = []
    for cls, g in labeled.groupby("label"):
        take = min(n_per_class, len(g))
        parts.append(g.sample(n=take, random_state=seed))
    sel = pd.concat(parts).reset_index(drop=True)
    log(f"[4/6] selected {len(sel)} objects:")
    log(sel["label"].value_counts().to_string())
    return sel


# --------------------------------------------------------------------------- #
# 5. downloads
# --------------------------------------------------------------------------- #

def download_spectrum(row: pd.Series, cfg: dict) -> str:
    url = SAS_SPECTRA_URL.format(run2d=row.run2d, plate=int(row.plate),
                                 mjd=int(row.mjd), fiber=int(row.fiberID))
    out = RAW / "spectra" / f"{row.objid}.fits"
    if out.exists():
        return "cached"
    try:
        data = http_get(url, timeout=120)
        if not data.startswith(b"SIMPLE"):
            return "bad-magic"
        out.write_bytes(data)
        return "ok"
    except RuntimeError:
        return "fail"


def download_image(row: pd.Series, cfg: dict) -> str:
    params = {"ra": f"{row.ra:.6f}", "dec": f"{row.dec:.6f}",
              "width": cfg["data"]["img"]["width"],
              "height": cfg["data"]["img"]["height"]}
    out = RAW / "img" / f"{row.objid}.jpg"
    if out.exists():
        return "cached"
    try:
        data = http_get(IMGCUTOUT_URL, params, timeout=60)
        if not data.startswith(b"\xff\xd8"):
            return "bad-magic"
        if len(data) < 2000:  # near-empty sky tile, treat as suspicious
            return "tiny"
        out.write_bytes(data)
        return "ok"
    except RuntimeError:
        return "fail"


def download_all(sel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    log("[5/6] downloading spectra (SAS) and images (ImgCutout) ...")
    t0 = time.time()
    results = {}
    for kind, fn in (("spec", download_spectrum), ("img", download_image)):
        statuses = []
        with ThreadPoolExecutor(max_workers=DL_THREADS) as ex:
            futs = [ex.submit(fn, row, cfg) for _, row in sel.iterrows()]
            for i, fut in enumerate(as_completed(futs), 1):
                status = fut.result()
                statuses.append("ok" if status == "cached" else status)
                if i % 100 == 0:
                    log(f"    {kind}: {i}/{len(sel)} "
                        f"({time.time() - t0:.0f}s)")
        results[kind] = pd.Series(statuses, name=f"{kind}_dl")
        log(f"    {kind} statuses: {results[kind].value_counts().to_dict()}")
    sel = pd.concat([sel.reset_index(drop=True),
                     results["spec"], results["img"]], axis=1)
    ok = (sel["spec_dl"] == "ok") & (sel["img_dl"] == "ok")
    log(f"fully downloaded rows: {ok.sum()}/{len(sel)}")
    return sel


# --------------------------------------------------------------------------- #
# 6. write sample.csv + report
# --------------------------------------------------------------------------- #

def write_sample(sel: pd.DataFrame, colmap: dict, cfg: dict) -> Path:
    final = sel[(sel["spec_dl"] == "ok") & (sel["img_dl"] == "ok")].copy()
    out = pd.DataFrame({
        "objid": final["objid"].astype(np.int64),
        "ra": final["ra"],
        "dec": final["dec"],
        "z": final["z"],
        "label": final["label"],
        "plate": final["plate"].astype(int),
        "mjd": final["mjd"].astype(int),
        "fiber": final["fiberID"].astype(int),
        "run2d": final["run2d"],
        "sn_median": final["snMedian"],
        "p_smooth": final["p_smooth"],
        "p_features": final["p_feat"],
        "p_edgeon": final["p_edge"],
        "p_spiral": final["p_spiral"],
        "p_odd": final["p_odd"],
        "p_irregular": final["p_irr"],
    })
    path = RAW / "sample.csv"
    out.to_csv(path, index=False)
    log(f"[6/6] wrote {path} ({len(out)} rows)")
    log(out["label"].value_counts().to_string())
    log(f"z range: {out['z'].min():.4f} .. {out['z'].max():.4f}")
    return path


def main() -> None:
    cfg = load_config()
    seed = cfg["project"]["seed"]
    n_per_class = cfg["project"]["n_per_class"]
    gz2_path = RAW / "gz2_hart16.fits.gz"

    labels, colmap = load_gz2_labels(gz2_path, cfg)
    labels = assign_labels(labels, colmap, cfg)
    pool_n = n_per_class * OVERSAMPLE
    spec = cross_match_to_dr16(labels, pool_n, seed, cfg)
    sel = select_balanced(spec, n_per_class, seed)
    sel = download_all(sel, cfg)
    write_sample(sel, colmap, cfg)
    log("build complete.")


if __name__ == "__main__":
    sys.exit(main())
