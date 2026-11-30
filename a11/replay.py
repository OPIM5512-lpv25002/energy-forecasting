"""Production-faithful replay on archived, as-issued NWS forecasts (bucket archive, Oct 30 - Nov 29 2026).

For each hourly issue time (:20) it rebuilds exactly what forecast-24h saw: the newest NWS forecast scraped by then
(latest_weather), the live five-minute load master up to issue hour - 1, the same make_features / issue_features,
gap filling and range_widen. Targets stop before the grading window (Mon Nov 30 00:00 ET = 05:00 UTC).
Actuals: metered hourly load (the final grade's source) where available, else live 5-minute load (the leaderboard's).

This period is AFTER all training data (ends Oct 15 2026) and BEFORE the grading window. It is used once, to check
the weather-source decision and the live calibration, not for a parameter search.
"""
import numpy as np
import pandas as pd

from a11_data import FEATURES, WEATHER, make_features, score, widen_range
from range_models import ISSUE_FEATURES, issue_features

A = "data_live/"
GRADING_START = pd.Timestamp("2026-11-30 05:00", tz="UTC")


def live_inputs():
    w = pd.read_csv(A + "bdl_weather_forecast_master.csv")
    w["scraped_hour_utc"] = pd.to_datetime(w["scraped_hour_utc"], utc=True)
    w["target_hour_utc"] = pd.to_datetime(w["target_hour_utc"], utc=True)
    f = pd.read_csv(A + "ct_load_5min_hourly_master.csv")
    f["hour_utc"] = pd.to_datetime(f["hour_utc"], utc=True)
    live = f.set_index("hour_utc")["load_mw_5min_avg"].sort_index()
    m = pd.read_csv(A + "ct_load_hourly_master.csv")
    m["hour_utc"] = pd.to_datetime(m["hour_utc"], utc=True)
    metered = m.set_index("hour_utc")["load_mw"].sort_index()
    return w, live, metered


def replay(models, start="2026-11-06 00:00", end=GRADING_START, load_offset=0.0):
    """models: dict name -> (estimator with 3-col predict, feature list, widen). Returns long DataFrame."""
    w, live, metered = live_inputs()
    issues = pd.date_range(pd.Timestamp(start, tz="UTC"), end - pd.Timedelta(hours=1), freq="h")
    rows = []
    for this_hour in issues:
        load = live[live.index <= this_hour - pd.Timedelta(hours=1)] + load_offset
        seen = w[w["scraped_hour_utc"] <= this_hour].sort_values(["target_hour_utc", "scraped_hour_utc"])
        weather = seen.drop_duplicates("target_hour_utc", keep="last").set_index("target_hour_utc")
        targets = pd.date_range(this_hour + pd.Timedelta(hours=1), periods=24, freq="h")
        X = make_features(targets, weather, load)
        X[WEATHER] = X[WEATHER].interpolate(limit_direction="both")
        X["load_yesterday_mw"] = X["load_yesterday_mw"].fillna(float(load.iloc[-1]))
        if X[WEATHER].isna().any().any():
            continue
        last_hour = min(this_hour - pd.Timedelta(hours=1), load.index.max())
        extra = issue_features(targets, this_hour, load, last_hour_utc=last_hour)
        extra["load_last_mw"] = extra["load_last_mw"].fillna(float(load.iloc[-1]))
        extra["load_last_vs_yday"] = extra["load_last_vs_yday"].fillna(0.0)
        extra["load_lastweek_mw"] = extra["load_lastweek_mw"].fillna(X["load_yesterday_mw"])
        X = pd.concat([X, extra], axis=1)
        for name, (model, feats, widen) in models.items():
            q = np.sort(np.asarray(model.predict(X[feats]), dtype=float), axis=1)
            q = widen_range(q, widen)
            rows.append(pd.DataFrame({"model": name, "issue_hour": this_hour, "target_utc": targets,
                                      "lead_hours": np.arange(1, 25), "low": q[:, 0], "mid": q[:, 1], "high": q[:, 2]}))
    out = pd.concat(rows, ignore_index=True)
    out = out[out["target_utc"] < end]
    out["y_live"] = live.reindex(out["target_utc"]).values
    out["y_metered"] = metered.reindex(out["target_utc"]).values
    return out


def summarize(out, actual="y_live"):
    res = []
    for name, g in out.dropna(subset=[actual]).groupby("model"):
        s = score(g[["low", "mid", "high"]].to_numpy(), g[actual])
        res.append({"model": name, "actual": actual, "n": len(g), **{k: round(v, 1) for k, v in s.items()}})
    return pd.DataFrame(res)
