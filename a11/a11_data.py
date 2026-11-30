"""A11 data: lead-expanded rows that mirror what forecast-24h sees at issue time.

Each row = (target hour t, lead L in 1..24). Issue hour I = t - L. Inputs:
  - the 11 starter FEATURES (make_features, word for word from forecast-24h), with the production rule for
    load_yesterday_mw at lead 24 (t - 24 = the issue hour, not over yet -> t - 25)
  - range_models.issue_features (newest complete load = I - 1, lead, last week, cyclic day of year, near holiday)
Weather comes in two versions:
  - "obs":  Bradley observations at t (what the notebook trains on)
  - "hrrr": the newest HRRR run that was published before issue time (init <= I - 2 h, ~1 h 45 min latency),
            i.e. an as-issued forecast at the right horizon. Used to stress-test calibration under weather error.
"""
import os
import sys

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

# one source of truth: the module production imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cloud_function", "forecast-24h"))

from range_models import ISSUE_FEATURES, issue_features

LOCAL = "America/New_York"
WEATHER = ["temp_f", "dewpoint_f", "rel_humidity_pct", "wind_speed_mph", "cloud_cover_pct"]
CALENDAR = ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]
FEATURES = CALENDAR + WEATHER + ["load_yesterday_mw"]
EXT_FEATURES = FEATURES + ISSUE_FEATURES
LEADS = np.arange(1, 25)


def make_features(hours_utc, weather, load):
    """Word for word from forecast-24h/main.py."""
    hours_utc = pd.DatetimeIndex(hours_utc)
    local = hours_utc.tz_convert(LOCAL)
    out = pd.DataFrame(index=hours_utc)
    out["hour"] = local.hour
    out["day_of_week"] = local.dayofweek
    out["month"] = local.month
    out["is_weekend"] = (local.dayofweek >= 5).astype(int)
    holidays = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2030-12-31")
    out["is_holiday"] = local.tz_localize(None).normalize().isin(holidays).astype(int)
    for column in WEATHER:
        out[column] = weather[column].reindex(hours_utc).values
    yesterday = load.reindex(hours_utc - pd.Timedelta(hours=24)).values
    hour_before = load.reindex(hours_utc - pd.Timedelta(hours=25)).values
    out["load_yesterday_mw"] = np.where(np.isnan(yesterday), hour_before, yesterday)
    return out[FEATURES]


def crps(actual, low, expected, high):
    """The course score per hour (MW): (0.5|y-m| + 0.1(h-l) + outside) / 1.5."""
    actual = np.asarray(actual, dtype=float)
    outside = np.clip(low - actual, 0, None) + np.clip(actual - high, 0, None)
    return (0.5 * np.abs(actual - expected) + 0.1 * (high - low) + outside) / 1.5


def widen_range(pred, widen):
    low = pred[:, 1] - widen * (pred[:, 1] - pred[:, 0])
    high = pred[:, 1] + widen * (pred[:, 2] - pred[:, 1])
    return np.column_stack([low, pred[:, 1], high])


def score(pred, actual):
    actual = np.asarray(actual, dtype=float)
    inside = (actual >= pred[:, 0]) & (actual <= pred[:, 2])
    return {"crps": float(np.mean(crps(actual, pred[:, 0], pred[:, 1], pred[:, 2]))),
            "coverage": 100 * float(np.mean(inside)),
            "width": float(np.mean(pred[:, 2] - pred[:, 0])),
            "mae": float(np.mean(np.abs(actual - pred[:, 1])))}


def load_course_data(path="data/bdl_ct_load_hourly_2023_2026.csv"):
    df = pd.read_csv(path, index_col="hour_utc", parse_dates=["hour_utc"])
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
    return df


def load_hrrr(path="data/bdl_hrrr_asissued_2023_2026.csv.gz"):
    h = pd.read_csv(path, parse_dates=["init_utc", "hour_utc"])
    for c in ["init_utc", "hour_utc"]:
        h[c] = pd.to_datetime(h[c], utc=True)
    return h.set_index(["init_utc", "hour_utc"])[WEATHER].sort_index()


def expanded(df, weather_source="obs", hrrr=None, start="2023-01-09"):
    """Lead-expanded table: one row per (target hour, lead). Columns EXT_FEATURES + y, target, issue, lead."""
    load = df["load_mw"]
    targets = df.index[df.index >= pd.Timestamp(start, tz="UTC")]
    base = make_features(targets, df, load)
    # production rule at lead 24: t-24 is the issue hour, which is not over -> t-25
    base24 = base.copy()
    base24["load_yesterday_mw"] = load.reindex(targets - pd.Timedelta(hours=25)).values
    parts = []
    for lead in LEADS:
        issue = targets - pd.Timedelta(hours=int(lead))
        X = (base24 if lead == 24 else base).copy()
        extra = issue_features(targets, issue, load)
        X = pd.concat([X, extra], axis=1)
        X["issue_utc"] = issue
        if weather_source == "hrrr":
            # newest run published before issue time: 6-hourly inits, ready ~1h45m after init; forecast runs at :20
            init = (issue - pd.Timedelta(hours=2)).floor("6h")
            key = pd.MultiIndex.from_arrays([init, targets])
            w = hrrr.reindex(key)
            for c in WEATHER:
                X[c] = w[c].values
        X["y"] = load.reindex(targets).values
        X["target_utc"] = targets
        parts.append(X.reset_index(drop=True))
    out = pd.concat(parts, ignore_index=True)
    out = out.dropna(subset=FEATURES + ISSUE_FEATURES + ["y"])
    return out


# Chronological folds inside 2023-2025 (Connecticut time). 2026 is NOT used for selection.
FOLDS = [
    ("F1 2024H2", "2024-07-01", "2025-01-01"),
    ("F2 2025H1", "2025-01-01", "2025-07-01"),
    ("F3 2025H2", "2025-07-01", "2026-01-01"),
]


def fold_masks(table, start, end):
    t_local = pd.DatetimeIndex(table["target_utc"]).tz_convert(LOCAL)
    s = pd.Timestamp(start, tz=LOCAL)
    e = pd.Timestamp(end, tz=LOCAL)
    # train only on target hours that are over before the validation period starts
    return np.asarray(t_local < s), np.asarray((t_local >= s) & (t_local < e))
