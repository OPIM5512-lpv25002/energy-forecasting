"""Production-faithful NWS replay (Nov 6-29 2026) of: starter QRF, shipped QRF v1, new boosters (obs- and HRRR-trained).

The two QRFs are refit exactly as the course notebook does (pipeline, 11 inputs, all course data, seed 42). The refit
shipped QRF was checked to give predictions identical (max diff 0.0 MW) to the file that was live on Nov 23-30.
Needs models/final_ext_obs_c1.joblib and models/final_ext_hrrr_c1.joblib (python final_fit.py ext obs c1 / ext hrrr c1).
Writes results/replay_c1.pkl, results/replay_c1_offset.pkl, results/replay_figures.pkl, results/replay_summary.csv.
"""
import joblib
import pandas as pd
from quantile_forest import RandomForestQuantileRegressor
from sklearn.pipeline import Pipeline

from a11_data import FEATURES, load_course_data, make_features
from replay import replay, summarize

df = load_course_data()
X_all = make_features(df.index, df, df["load_mw"]).iloc[25:]
y_all = df["load_mw"].loc[X_all.index]


def notebook_qrf(leaf, mf):
    return Pipeline([("forest", RandomForestQuantileRegressor(n_estimators=100, min_samples_leaf=leaf, max_features=mf,
                     default_quantiles=[0.1, 0.5, 0.9], random_state=42, n_jobs=-1))]).fit(X_all, y_all)


cal = pd.read_csv("results/calibrated_summary.csv").set_index("name")["widen"]
starter, qrf = notebook_qrf(10, 1.0), notebook_qrf(2, 0.5)
mo = joblib.load("models/final_ext_obs_c1.joblib")
mh = joblib.load("models/final_ext_hrrr_c1.joblib")
models = {"starter": (starter, FEATURES, 1.0), "live_qrf_w1.1": (qrf, FEATURES, 1.1),
          "hgb_obs_c1": (mo, mo.features, cal["hgb_ext_obs_c1"]),
          "hgb_hrrr_c1": (mh, mh.features, cal["hgb_ext_hrrr_c1"])}
out = replay(models)
out.to_pickle("results/replay_c1.pkl")
outo = replay({k: v for k, v in models.items() if k.startswith("hgb")}, load_offset=-29.5)
outo["model"] += "_offset"
outo.to_pickle("results/replay_c1_offset.pkl")
fig = out[out["model"].isin(["starter", "live_qrf_w1.1", "hgb_obs_c1"])].copy()
fig["model"] = fig["model"].map({"starter": "starter", "live_qrf_w1.1": "qrf", "hgb_obs_c1": "new"})
fig.to_pickle("results/replay_figures.pkl")
both = pd.concat([out, outo])
r = pd.concat([summarize(both, "y_live"), summarize(both, "y_metered")])
r.to_csv("results/replay_summary.csv", index=False)
print(r.to_string())
