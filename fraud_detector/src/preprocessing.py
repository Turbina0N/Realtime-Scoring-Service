from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EARTH_R = 6371.0
NYC_LAT, NYC_LON = 40.758, -73.9855

BASE_CAT_NAMES = ["location_cluster", "location", "type_house", "host_name"]
EXTRA_CAT_NAMES = ["geo_cell_2", "geo_cell_3"]
CAT_NAMES = BASE_CAT_NAMES + EXTRA_CAT_NAMES


def _haversine_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la1, lo1 = np.radians(lat), np.radians(lon)
    la2, lo2 = np.radians(NYC_LAT), np.radians(NYC_LON)
    dlat, dlon = la2 - la1, lo2 - lo1
    a = np.sin(dlat / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _bearing_degree(lat1: np.ndarray, lon1: np.ndarray) -> np.ndarray:
    la1 = np.radians(lat1.astype(float))
    lo1 = np.radians(lon1.astype(float))
    la2 = np.full_like(la1, np.radians(NYC_LAT), dtype=float)
    lo2 = np.full_like(lo1, np.radians(NYC_LON), dtype=float)
    dlon = lo2 - lo1
    x = np.sin(dlon) * np.cos(la2)
    y = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df.copy()
    t["name_len"] = t["name"].fillna("").str.len()
    t["name_words"] = t["name"].fillna("").str.split().str.len().fillna(0)
    t["host_name_len"] = t["host_name"].fillna("").str.len()

    dt = pd.to_datetime(t["last_dt"], errors="coerce")
    t["last_dt_missing"] = dt.isna().astype(int)
    t["last_dt_year"] = dt.dt.year.fillna(2018.0)
    t["last_dt_month"] = dt.dt.month.fillna(0)
    t["last_dt_dow"] = dt.dt.dayofweek.fillna(0)
    try:
        t["last_dt_woy"] = dt.dt.isocalendar().week.fillna(0).astype(int)
    except (AttributeError, TypeError):
        t["last_dt_woy"] = dt.dt.dayofyear.fillna(0)
    t["is_weekend"] = (t["last_dt_dow"] >= 5).astype(int)

    t["month_sin"] = np.sin(2 * np.pi * t["last_dt_month"] / 12.0)
    t["month_cos"] = np.cos(2 * np.pi * t["last_dt_month"] / 12.0)
    t["dow_sin"] = np.sin(2 * np.pi * t["last_dt_dow"] / 7.0)
    t["dow_cos"] = np.cos(2 * np.pi * t["last_dt_dow"] / 7.0)

    t["log_sum"] = np.log1p(t["sum"].clip(lower=0))
    t["log_min_days"] = np.log1p(t["min_days"].clip(lower=0))
    t["log_amt_reviews"] = np.log1p(t["amt_reviews"].fillna(0).clip(lower=0))
    t["log_avg_reviews"] = np.log1p(t["avg_reviews"].fillna(0).clip(lower=0))
    t["log_total_host"] = np.log1p(t["total_host"].fillna(0).clip(lower=0))

    t["haversine_km"] = _haversine_km(t["lat"].values, t["lon"].values)
    t["log_haversine"] = np.log1p(t["haversine_km"].clip(lower=0))
    t["bearing"] = _bearing_degree(t["lat"].values, t["lon"].values)
    t["sum_per_min_day"] = t["sum"] / t["min_days"].clip(lower=1)
    t["reviews_per_min_day"] = t["amt_reviews"].fillna(0) / t["min_days"].clip(lower=1)
    t["lat_lon"] = t["lat"] * t["lon"]
    t["avg_x_amt_reviews"] = t["avg_reviews"].fillna(0) * t["amt_reviews"].fillna(0)

    t["lat_r2"] = t["lat"].round(2)
    t["lon_r2"] = t["lon"].round(2)
    t["lat_r3"] = t["lat"].round(3)
    t["lon_r3"] = t["lon"].round(3)
    t["geo_cell_2"] = t["lat_r2"].astype(str) + "_" + t["lon_r2"].astype(str)
    t["geo_cell_3"] = t["lat_r3"].astype(str) + "_" + t["lon_r3"].astype(str)
    return t


def _apply_freq_features(df: pd.DataFrame, freq_maps: dict[str, dict[str, float]]) -> pd.DataFrame:
    te = df.copy()
    for c, fmap in freq_maps.items():
        fc = f"{c}_freq"
        te[fc] = (
            te[c].astype(str).fillna("missing")
            .map(fmap)
            .fillna(0.0)
            .astype(float)
        )
    return te


def _apply_cat_codes_lgb(df: pd.DataFrame, cat_codes: dict[str, dict[str, int]]) -> pd.DataFrame:
    te = df.copy()
    for c, mapping in cat_codes.items():
        te[c] = te[c].astype(str).fillna("missing").map(mapping).fillna(-1).astype(int)
    return te


def _apply_cat_strings_cb(df: pd.DataFrame) -> pd.DataFrame:
    te = df.copy()
    for c in CAT_NAMES:
        te[c] = te[c].astype(str).fillna("missing")
    return te


def load_artifacts(path: str | Path = "/app/models/preprocess_artifacts.pkl") -> dict:
    resolved = Path(path)
    if not resolved.exists():
        resolved = Path(__file__).resolve().parent.parent / "models" / "preprocess_artifacts.pkl"
    with open(resolved, "rb") as f:
        return pickle.load(f)


def transform_test(test_raw: pd.DataFrame, artifacts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    te = add_features(test_raw)
    te = _apply_freq_features(te, artifacts["freq_maps"])

    te_lgb = _apply_cat_codes_lgb(te, artifacts["cat_codes_lgb"])
    num_cols = artifacts["num_cols"]
    medians_lgb = pd.Series(artifacts["medians_lgb"])
    te_lgb[num_cols] = te_lgb[num_cols].fillna(medians_lgb)
    x_te_lgb = te_lgb[artifacts["feature_cols_lgb"]].copy()

    te_cb = _apply_cat_strings_cb(te)
    for c in num_cols:
        te_cb[c] = te_cb[c].fillna(artifacts["medians_cb"][c])
    x_te_cb = te_cb[artifacts["feature_cols_cb"]].copy()

    logger.info("Preprocessing done: LGB shape=%s, CB shape=%s", x_te_lgb.shape, x_te_cb.shape)
    return x_te_lgb, x_te_cb
