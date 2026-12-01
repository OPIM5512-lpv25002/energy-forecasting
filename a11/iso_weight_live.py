"""Re-score the live blend at other ISO weights / range scales, using production's own forecasts since the blend went live.
Live run: expected = 0.4*b + 0.6*iso (iso = newest ISO version issued by issue_hour+10min); band = boosters' unwidened band.
Recover b = (expected - 0.6*iso)/0.4, keep the band offsets, re-blend at (w, s), score on live (5-min) load."""
import numpy as np, pandas as pd
from a11_data import score
f = pd.read_csv("data_dec1/forecasts_master.csv")
for c in ["issued_at_utc", "target_hour_utc"]: f[c] = pd.to_datetime(f[c], utc=True)
f = f[(f.model_version == "2026-11-30T17:54:13Z") & (f.issued_at_utc >= "2026-11-30 18:23:00+00:00")].copy()
f["issue_hour"] = f.issued_at_utc.dt.floor("h")
f = f[f.issued_at_utc.dt.minute < 36]                       # what the hourly collector would have seen
f = f.sort_values("issued_at_utc").groupby(["issue_hour", "target_hour_utc"]).tail(1)
iso = pd.read_csv("data_dec1/isone_ct_forecast_master.csv")
for c in ["issued_at_utc", "target_hour_utc"]: iso[c] = pd.to_datetime(iso[c], utc=True)
f["cutoff"] = f.issue_hour + pd.Timedelta(minutes=10)
m = pd.merge_asof(f.sort_values("cutoff"), iso.rename(columns={"issued_at_utc": "iso_issued"}).sort_values("iso_issued"),
                  left_on="cutoff", right_on="iso_issued", by="target_hour_utc", direction="backward")
m["iso_age_h"] = (m.cutoff - m.iso_issued).dt.total_seconds() / 3600
print("ISO matched:", m.isone_forecast_mw.notna().mean(), "max age h:", round(m.iso_age_h.max(), 1))
m = m[m.isone_forecast_mw.notna() & (m.iso_age_h <= 18)]
m["b"] = (m.predicted_load_mw - 0.6 * m.isone_forecast_mw) / 0.4
m["dlo"], m["dhi"] = m.predicted_load_mw - m.predicted_low_mw, m.predicted_high_mw - m.predicted_load_mw
ld = pd.read_csv("data_dec1/ct_load_5min_hourly_master.csv"); ld["hour_utc"] = pd.to_datetime(ld.hour_utc, utc=True)
ld = ld[ld.n_intervals >= 12].set_index("hour_utc").load_mw_5min_avg
m["y"] = m.target_hour_utc.map(ld); m = m.dropna(subset=["y"])
print(f"rows {len(m)}, target hours {m.target_hour_utc.nunique()} ({m.target_hour_utc.min()} .. {m.target_hour_utc.max()}), runs {m.issue_hour.nunique()}")
print("avg miss MW: boosters %.1f  ISO %.1f  live blend %.1f" % ((m.b-m.y).abs().mean(), (m.isone_forecast_mw-m.y).abs().mean(), (m.predicted_load_mw-m.y).abs().mean()))
def pred(w, s):
    c = w * m.b + (1 - w) * m.isone_forecast_mw
    return np.column_stack([c - s * m.dlo, c, c + s * m.dhi])
rows = [dict(w=w, s=s, **score(pred(w, s), m.y)) for w in np.round(np.arange(0, 1.01, .1), 1) for s in np.round(np.arange(.5, 1.51, .1), 1)]
t = pd.DataFrame(rows); t.to_csv("results/iso_weight_live.csv", index=False)
print("\nCRPS by weight on boosters (rows) x range scale (cols):")
print(t.pivot(index="w", columns="s", values="crps").round(1).to_string())
print("\ninside % at s=1.0 / 0.8 / 0.7:"); print(t[t.s.isin([1.0, .8, .7])].pivot(index="w", columns="s", values="coverage").round(0).to_string())
print("\nwidth at w=0.4:", t[t.w == .4][["s", "width"]].round(0).to_dict("records"))
# per-half stability: first vs second half of target hours
mid = m.target_hour_utc.sort_values().unique()[len(m.target_hour_utc.unique()) // 2]
for name, g in [("early", m[m.target_hour_utc < mid]), ("late", m[m.target_hour_utc >= mid])]:
    out = []
    for w, s in [(.4, 1.0), (.2, 1.0), (.2, .8), (.1, .8), (0, .8)]:
        c = w * g.b + (1 - w) * g.isone_forecast_mw
        out.append(f"w{w}/s{s}: {score(np.column_stack([c - s*g.dlo, c, c + s*g.dhi]), g.y)['crps']:.1f}")
    print(name, g.target_hour_utc.nunique(), "h |", "  ".join(out))
