"""Train high-damage classifiers and score NOAA Storm Events years 2020-2024.

High damage = DAMAGE_TOTAL >= $10,000 (above the $6,000 median of damaging storms).
Point and zone models match the existing geography split.
Train on 2009-2019, then score five later years as a true future test.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import shutil
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DATA_DIR = Path(__file__).resolve().parent / "dataSciProject"
MODEL_DIR = DATA_DIR / "models"
NOAA_FTP = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
TEST_YEARS = list(range(2020, 2025))
HIGH_DAMAGE_USD = 10_000
MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
EF_MAP = {"EF0": 0, "EF1": 1, "EF2": 2, "EF3": 3, "EF4": 4, "EF5": 5}
POINT_FEATURES = [
    "EVENT_TYPE", "MONTH_NAME", "strength", "lat", "lon",
    "log_home_value", "log_housing",
]
ZONE_FEATURES = [
    "EVENT_TYPE", "MONTH_NAME", "strength", "log_home_value", "log_housing",
]
CAT_FEATURES = ["EVENT_TYPE", "MONTH_NAME"]
KEEP_TYPES = [
    "Thunderstorm Wind", "Hail", "Flash Flood", "Flood",
    "Heavy Rain", "Tornado", "Marine Thunderstorm Wind",
    "Winter Weather", "Winter Storm", "High Wind", "Drought", "Heavy Snow",
    "Strong Wind", "Heat", "Blizzard", "Extreme Cold/Wind Chill",
    "Excessive Heat", "Dense Fog", "Frost/Freeze",
]
STATE_FIPS_TO_USPS = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE",
    11: "DC", 12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA",
    20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN",
    28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM",
    36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI",
    45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA",
    54: "WV", 55: "WI", 56: "WY", 60: "AS", 66: "GU", 69: "MP", 72: "PR", 78: "VI",
}
CENSUS_COLS = ["population", "median_household_income", "median_home_value", "housing_units"]
CLF_PARAMS = dict(
    max_depth=6,
    learning_rate=0.08,
    max_iter=200,
    l2_regularization=0.1,
    random_state=42,
    categorical_features="from_dtype",
)


def parse_damage(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.upper()
    multiplier = text.str.extract(r"([KMB])$", expand=False).map(
        {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    )
    amount = pd.to_numeric(text.str.replace(r"[KMB]$", "", regex=True), errors="coerce")
    return (amount * multiplier.fillna(1)).fillna(0)


def add_high_damage_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["strength"] = pd.to_numeric(out["MAGNITUDE"], errors="coerce")
    is_tornado = out["EVENT_TYPE"] == "Tornado"
    out.loc[is_tornado, "strength"] = out.loc[is_tornado, "TOR_F_SCALE"].map(EF_MAP)
    out["log_home_value"] = np.log1p(out["median_home_value"])
    out["log_housing"] = np.log1p(out["housing_units"])
    out["high_damage"] = (out["DAMAGE_TOTAL"] >= HIGH_DAMAGE_USD).astype(int)
    out["EVENT_TYPE"] = out["EVENT_TYPE"].astype("category")
    out["MONTH_NAME"] = pd.Categorical(out["MONTH_NAME"], categories=MONTH_ORDER, ordered=True)
    return out


def split_geo(frame: pd.DataFrame):
    point = frame.loc[
        frame["has_point"]
        & frame["lat"].between(15, 72)
        & frame["lon"].between(-180, -60)
    ].copy()
    zone = frame.loc[~frame["has_point"]].copy()
    return point, zone


def classify_metrics(y_true, p, label: str) -> dict:
    pred = (p >= 0.5).astype(int)
    metrics = {
        "label": label,
        "n": int(len(y_true)),
        "high_rate": float(np.mean(y_true)),
        "auc": float(roc_auc_score(y_true, p)) if len(np.unique(y_true)) > 1 else np.nan,
        "ap": float(average_precision_score(y_true, p)) if len(np.unique(y_true)) > 1 else np.nan,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, p)),
        "pred_rate": float(pred.mean()),
        "mean_p": float(np.mean(p)),
    }
    print(
        f"{label}: n={metrics['n']:,}  high={metrics['high_rate']:.1%}  "
        f"AUC={metrics['auc']:.3f}  AP={metrics['ap']:.3f}  "
        f"P={metrics['precision']:.3f}  R={metrics['recall']:.3f}  "
        f"F1={metrics['f1']:.3f}  mean_p={metrics['mean_p']:.3f}  "
        f"actual_high={metrics['high_rate']:.3f}"
    )
    return metrics


def train_high_damage_clf(train: pd.DataFrame, features, label: str):
    clf = HistGradientBoostingClassifier(**CLF_PARAMS)
    clf.fit(train[features], train["high_damage"])
    print(f"fitted {label}: train {len(train):,}  high {train['high_damage'].mean():.1%}")
    return clf


def bundle_high_damage(clf, features, train: pd.DataFrame, metrics: dict, label: str) -> dict:
    return {
        "label": label,
        "features": features,
        "clf": clf,
        "threshold_usd": HIGH_DAMAGE_USD,
        "metrics": metrics,
        "categories": {col: list(train[col].cat.categories) for col in CAT_FEATURES},
        "month_order": MONTH_ORDER,
        "ef_map": EF_MAP,
        "target": "high_damage",
    }


def predict_high_damage(bundle: dict, rows: pd.DataFrame) -> np.ndarray:
    X = rows[bundle["features"]].copy()
    for col in CAT_FEATURES:
        X[col] = pd.Categorical(X[col], categories=bundle["categories"][col], ordered=True)
    return bundle["clf"].predict_proba(X)[:, 1]


def ftp_listing() -> str:
    with urllib.request.urlopen(NOAA_FTP, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def latest_noaa_file(listing: str, prefix: str, year: int) -> str:
    pattern = rf'href="({re.escape(prefix)}-ftp_v1.0_d{year}_c\d+\.csv\.gz)"'
    names = re.findall(pattern, listing)
    if not names:
        raise FileNotFoundError(f"no NOAA file for {prefix} {year}")
    return sorted(names)[-1]


def download_year_files(years, listing: str | None = None):
    if listing is None:
        print("fetching NOAA file list...")
        listing = ftp_listing()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for year in years:
        for prefix in ("StormEvents_details", "StormEvents_locations"):
            name = latest_noaa_file(listing, prefix, year)
            dest_gz = DATA_DIR / name
            dest_csv = dest_gz.with_suffix("")
            if dest_csv.exists() and dest_csv.stat().st_size > 0:
                print(f"already unzipped {dest_csv.name}")
                paths.append(dest_csv)
                continue
            if not dest_gz.exists() or dest_gz.stat().st_size == 0:
                url = NOAA_FTP + name
                print(f"downloading {name} ...")
                urllib.request.urlretrieve(url, dest_gz)
            print(f"unzipping {dest_gz.name}")
            with gzip.open(dest_gz, "rb") as src, open(dest_csv, "wb") as dst:
                shutil.copyfileobj(src, dst)
            paths.append(dest_csv)
    return paths


def load_prefix_years(prefix: str, years) -> pd.DataFrame:
    frames = []
    for year in years:
        matches = sorted(DATA_DIR.glob(f"{prefix}-ftp_v1.0_d{year}_*.csv"))
        csvs = [p for p in matches if p.suffix == ".csv"]
        if not csvs:
            raise FileNotFoundError(f"missing {prefix} csv for {year}")
        path = csvs[-1]
        print(f"reading {path.name}")
        frames.append(pd.read_csv(path, low_memory=False))
    return pd.concat(frames, ignore_index=True)


def attach_census(events: pd.DataFrame) -> pd.DataFrame:
    census_county = pd.read_csv(DATA_DIR / "census_county_acs.csv", dtype={"fips": str})
    census_state = pd.read_csv(DATA_DIR / "census_state_acs.csv", dtype={"fips": str})
    census_county["fips"] = census_county["fips"].str.zfill(5)
    census_state["fips"] = census_state["fips"].str.zfill(2)

    out = events.copy()
    out["state_fips"] = out["STATE_FIPS"].astype(int).astype(str).str.zfill(2)
    out["county_fips"] = pd.Series(pd.NA, index=out.index, dtype="string")
    c_mask = out["CZ_TYPE"] == "C"
    out.loc[c_mask, "county_fips"] = (
        out.loc[c_mask, "state_fips"]
        + out.loc[c_mask, "CZ_FIPS"].astype(int).astype(str).str.zfill(3)
    )
    out["zone_id"] = pd.Series(pd.NA, index=out.index, dtype="string")
    z_mask = out["CZ_TYPE"] == "Z"
    out.loc[z_mask, "zone_id"] = (
        out.loc[z_mask, "STATE_FIPS"].map(STATE_FIPS_TO_USPS)
        + out.loc[z_mask, "CZ_FIPS"].astype(int).astype(str).str.zfill(3)
    )
    out = out.merge(
        census_county[["fips", "name", *CENSUS_COLS]].rename(
            columns={"fips": "county_fips", "name": "county_name"}
            | {c: f"county_{c}" for c in CENSUS_COLS}
        ),
        on="county_fips",
        how="left",
    )
    out = out.merge(
        census_state[["fips", "name", *CENSUS_COLS]].rename(
            columns={"fips": "state_fips", "name": "state_census_name"}
            | {c: f"state_{c}" for c in CENSUS_COLS}
        ),
        on="state_fips",
        how="left",
    )
    use_county = out["county_population"].notna()
    out["census_level"] = np.where(use_county, "county", "state")
    for col in CENSUS_COLS:
        out[col] = out[f"county_{col}"].where(use_county, out[f"state_{col}"])
    return out


def prepare_noaa_years(years) -> pd.DataFrame:
    details = load_prefix_years("StormEvents_details", years)
    locations = load_prefix_years("StormEvents_locations", years)
    details["DAMAGE_PROPERTY"] = parse_damage(details["DAMAGE_PROPERTY"])
    details["DAMAGE_CROPS"] = parse_damage(details["DAMAGE_CROPS"])
    details["DAMAGE_TOTAL"] = details["DAMAGE_PROPERTY"] + details["DAMAGE_CROPS"]
    details = details[details["EVENT_TYPE"].isin(KEEP_TYPES)].copy()
    loc = locations.drop(columns=["EPISODE_ID"], errors="ignore")
    storms = details.merge(loc, on="EVENT_ID", how="left")
    events = storms.drop_duplicates("EVENT_ID").copy()
    events["lat"] = events["BEGIN_LAT"].fillna(events.get("LATITUDE"))
    events["lon"] = events["BEGIN_LON"].fillna(events.get("LONGITUDE"))
    events["has_point"] = events["lat"].notna() & events["lon"].notna()
    events = attach_census(events)
    print(
        f"prepared {len(events):,} events for years {years[0]}-{years[-1]} "
        f"({int(events['has_point'].sum()):,} point, "
        f"{int((~events['has_point']).sum()):,} zone)"
    )
    return events


def score_frame(frame: pd.DataFrame, point_bundle: dict, zone_bundle: dict) -> pd.DataFrame:
    modeled = add_high_damage_features(frame)
    point, zone = split_geo(modeled)
    scored_parts = []
    if len(point):
        point = point.copy()
        point["p_high_damage"] = predict_high_damage(point_bundle, point)
        point["model"] = "point"
        scored_parts.append(point)
    if len(zone):
        zone = zone.copy()
        zone["p_high_damage"] = predict_high_damage(zone_bundle, zone)
        zone["model"] = "zone"
        scored_parts.append(zone)
    scored = pd.concat(scored_parts, ignore_index=True)
    scored["pred_high_damage"] = (scored["p_high_damage"] >= 0.5).astype(int)
    return scored


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    events = pd.read_csv(DATA_DIR / "events_with_census.csv", low_memory=False)
    modeled = add_high_damage_features(events)
    point, zone = split_geo(modeled)

    # Fair in-sample holdout matching the rest of the project.
    point_train, point_hold = point[point["YEAR"] <= 2016], point[point["YEAR"] >= 2017]
    zone_train, zone_hold = zone[zone["YEAR"] <= 2016], zone[zone["YEAR"] >= 2017]
    print("\n=== 2009-2016 train / 2017-2019 holdout ===")
    point_hold_clf = train_high_damage_clf(point_train, POINT_FEATURES, "point holdout")
    zone_hold_clf = train_high_damage_clf(zone_train, ZONE_FEATURES, "zone holdout")
    p_point = point_hold_clf.predict_proba(point_hold[POINT_FEATURES])[:, 1]
    p_zone = zone_hold_clf.predict_proba(zone_hold[ZONE_FEATURES])[:, 1]
    hold_point = classify_metrics(point_hold["high_damage"], p_point, "point 2017-2019")
    hold_zone = classify_metrics(zone_hold["high_damage"], p_zone, "zone 2017-2019")

    # Production models: train on all 2009-2019, then test on 2020-2024.
    print("\n=== 2009-2019 production fit ===")
    point_clf = train_high_damage_clf(point, POINT_FEATURES, "point 2009-2019")
    zone_clf = train_high_damage_clf(zone, ZONE_FEATURES, "zone 2009-2019")
    point_bundle = bundle_high_damage(point_clf, POINT_FEATURES, point, hold_point, "Point high-damage")
    zone_bundle = bundle_high_damage(zone_clf, ZONE_FEATURES, zone, hold_zone, "Zone high-damage")
    point_path = MODEL_DIR / "point_high_damage.joblib"
    zone_path = MODEL_DIR / "zone_high_damage.joblib"
    joblib.dump(point_bundle, point_path)
    joblib.dump(zone_bundle, zone_path)
    print(f"saved {point_path}")
    print(f"saved {zone_path}")

    print("\n=== download and score 2020-2024 ===")
    download_year_files(TEST_YEARS)
    future = prepare_noaa_years(TEST_YEARS)
    scored = score_frame(future, point_bundle, zone_bundle)
    print("\n=== 2020-2024 test ===")
    overall = classify_metrics(scored["high_damage"], scored["p_high_damage"], "all 2020-2024")
    by_model = []
    for kind, part in scored.groupby("model"):
        by_model.append(classify_metrics(part["high_damage"], part["p_high_damage"], f"{kind} 2020-2024"))
    print("\nby year:")
    year_rows = []
    for year, part in scored.groupby("YEAR"):
        year_rows.append(classify_metrics(part["high_damage"], part["p_high_damage"], str(int(year))))

    out_cols = [
        "EVENT_ID", "YEAR", "MONTH_NAME", "EVENT_TYPE", "STATE", "CZ_NAME",
        "lat", "lon", "has_point", "model", "DAMAGE_TOTAL", "high_damage",
        "p_high_damage", "pred_high_damage",
    ]
    out_path = DATA_DIR / "high_damage_test_2020_2024.csv"
    scored[out_cols].to_csv(out_path, index=False)
    print(f"\nwrote {out_path} ({len(scored):,} rows)")

    summary = {
        "threshold_usd": HIGH_DAMAGE_USD,
        "holdout_2017_2019": {"point": hold_point, "zone": hold_zone},
        "test_2020_2024": {
            "overall": overall,
            "by_model": {row["label"]: row for row in by_model},
            "by_year": {row["label"]: row for row in year_rows},
        },
    }
    summary_path = DATA_DIR / "high_damage_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {summary_path}")
    print("\nTop predicted-high storms in the 2020-2024 test:")
    top = scored.sort_values("p_high_damage", ascending=False).head(8)
    print(
        top[["YEAR", "EVENT_TYPE", "STATE", "DAMAGE_TOTAL", "p_high_damage", "high_damage"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
