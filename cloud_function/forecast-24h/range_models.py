# range_models.py: shared by training (A11 notebook/scripts) and production (cloud_function/forecast-24h).
#
# 1. issue_features(): extra inputs that are known at the moment forecast-24h runs (issue time), so the model can use
#    the newest observed load and how far ahead it is forecasting. Same function in training and production.
# 2. QuantileTriple: three quantile models (q0.1, q0.5, q0.9) behind ONE predict() that returns 3 columns
#    (low, expected, high), which is the "range_model" contract of forecast-24h. Rows are sorted, so no crossing.
#
# Only scikit-learn / numpy / pandas objects are pickled inside QuantileTriple, so the joblib file loads anywhere this
# module is importable (it ships next to main.py in the Cloud Function).

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

LOCAL = "America/New_York"

# Inputs added on top of the 11 starter FEATURES. All are computable at issue time from the load history and the
# target hour alone (no future load, no new weather source).
ISSUE_FEATURES = [
    "lead_hours",          # 1..24: hours between the issue hour and the target hour
    "load_last_mw",        # newest COMPLETE hour of load at issue time (issue hour - 1)
    "load_last_vs_yday",   # load_last_mw minus the load 24 h before that hour (is today running above yesterday?)
    "load_lastweek_mw",    # load at the target hour one week earlier (always over for leads <= 24)
    "doy_sin",             # day of year on a circle (Dec 31 sits next to Jan 1)
    "doy_cos",
    "near_holiday",        # the day before or after a federal holiday
]


def issue_features(targets_utc, issue_hour_utc, load, last_hour_utc=None):
    """Extra inputs for each target hour, given the hour the forecast is issued in.

    targets_utc:    DatetimeIndex (UTC) of the hours being forecast.
    issue_hour_utc: scalar Timestamp or array of Timestamps (UTC, floored to the hour); production = the hour it runs in.
                    The newest complete load hour is issue_hour - 1 h.
    load:           Series of Connecticut load (MW) indexed by UTC hour.
    last_hour_utc:  production only: the newest complete load hour actually available, if issue_hour - 1 h is late.
    """
    targets_utc = pd.DatetimeIndex(targets_utc)
    if np.ndim(issue_hour_utc) == 0:
        issue = pd.DatetimeIndex([pd.Timestamp(issue_hour_utc)] * len(targets_utc))
    else:
        issue = pd.DatetimeIndex(issue_hour_utc)
    if issue.tz is None:
        issue = issue.tz_localize("UTC")
    out = pd.DataFrame(index=targets_utc)
    out["lead_hours"] = ((targets_utc - issue) / pd.Timedelta(hours=1)).astype(int)
    last_hour = issue - pd.Timedelta(hours=1)
    if last_hour_utc is not None:
        last_hour = pd.DatetimeIndex([min(h, pd.Timestamp(last_hour_utc)) for h in last_hour])
    out["load_last_mw"] = load.reindex(last_hour).values
    out["load_last_vs_yday"] = out["load_last_mw"].values - load.reindex(last_hour - pd.Timedelta(hours=24)).values
    out["load_lastweek_mw"] = load.reindex(targets_utc - pd.Timedelta(hours=168)).values
    local = targets_utc.tz_convert(LOCAL)
    doy = (local.dayofyear - 1) / 365.25
    out["doy_sin"] = np.sin(2 * np.pi * doy)
    out["doy_cos"] = np.cos(2 * np.pi * doy)
    from pandas.tseries.holiday import USFederalHolidayCalendar
    holidays = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2030-12-31")
    day = local.tz_localize(None).normalize()
    out["near_holiday"] = (day.isin(holidays + pd.Timedelta(days=1)) | day.isin(holidays - pd.Timedelta(days=1))).astype(int)
    return out[ISSUE_FEATURES]


class QuantileTriple(BaseEstimator, RegressorMixin):
    """Three already-fitted quantile regressors (low, mid, high) on the same inputs. predict() -> (n, 3) sorted."""

    def __init__(self, low=None, mid=None, high=None, features=None):
        self.low = low
        self.mid = mid
        self.high = high
        self.features = features

    def fit(self, X, y):
        Xf = X[self.features] if self.features is not None else X
        for m in (self.low, self.mid, self.high):
            m.fit(Xf, y)
        return self

    def predict(self, X):
        Xf = X[self.features] if self.features is not None else X
        q = np.column_stack([np.asarray(m.predict(Xf), dtype=float) for m in (self.low, self.mid, self.high)])
        return np.sort(q, axis=1)
