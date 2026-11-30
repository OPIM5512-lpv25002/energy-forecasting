"""A11 experiments: chronological folds inside 2023-2025, scored with the course CRPS on every (hour, lead 1..24).

Stage "baselines": starter QRF and the shipped tuned QRF (leaf 2, max_features 0.5), 11 inputs.
Stage "hgb":       three HistGradientBoosting quantile models (q0.1/0.5/0.9), feature set x training weather x config.
Every run appends to results/experiments.csv and saves out-of-fold predictions to results/oof/<name>.pkl.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from quantile_forest import RandomForestQuantileRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from a11_data import EXT_FEATURES, FEATURES, FOLDS, fold_masks, score, widen_range

os.makedirs("results/oof", exist_ok=True)
SEED = 42
TABLES = {}


def table(src):
    if src not in TABLES:
        TABLES[src] = pd.read_pickle(f"data/expanded_{src}.pkl").reset_index(drop=True)
    return TABLES[src]


def log(row):
    path = "results/experiments.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}))


def summarize(name, oof, extra):
    """oof: DataFrame with y, low, mid, high, lead_hours, fold, eval_weather."""
    for ev, g in oof.groupby("eval_weather"):
        pred = g[["low", "mid", "high"]].to_numpy()
        row = {"name": name, "eval_weather": ev, **extra}
        row.update({f"w1_{k}": v for k, v in score(pred, g["y"]).items()})
        for f, gf in g.groupby("fold"):
            row[f"crps_{f.split()[0]}"] = score(gf[["low", "mid", "high"]].to_numpy(), gf["y"])["crps"]
        log(row)


def fit_qrf(name, leaf, mf, train_weather="obs"):
    t0 = time.time()
    rows = []
    for fname, s, e in FOLDS:
        tr_tab = table(train_weather)
        tr, _ = fold_masks(tr_tab, s, e)
        # QRF inputs do not depend on lead (except lead 24's load_yesterday): fit on one row per target hour
        trd = tr_tab[tr & (tr_tab["lead_hours"].values == 1)]
        m = RandomForestQuantileRegressor(n_estimators=100, min_samples_leaf=leaf, max_features=mf,
                                          default_quantiles=[0.1, 0.5, 0.9], random_state=SEED, n_jobs=-1)
        m.fit(trd[FEATURES], trd["y"])
        for ev in ["obs", "hrrr"]:
            vt = table(ev)
            _, va = fold_masks(vt, s, e)
            v = vt[va]
            # predict only the distinct input rows (leads 1..23 share inputs under obs weather)
            key = v[FEATURES].round(4)
            uniq = key.drop_duplicates()
            p = m.predict(uniq)
            lut = pd.DataFrame(p, columns=["low", "mid", "high"])
            merged = key.merge(pd.concat([uniq.reset_index(drop=True), lut], axis=1), on=FEATURES, how="left")
            rows.append(pd.DataFrame({"y": v["y"].values, "low": merged["low"].values, "mid": merged["mid"].values,
                                      "high": merged["high"].values, "lead_hours": v["lead_hours"].values,
                                      "target_utc": v["target_utc"].values, "fold": fname, "eval_weather": ev}))
    oof = pd.concat(rows, ignore_index=True)
    oof.to_pickle(f"results/oof/{name}.pkl")
    summarize(name, oof, {"algo": "QRF", "features": "base11", "train_weather": train_weather,
                          "params": json.dumps({"min_samples_leaf": leaf, "max_features": mf, "n_estimators": 100}),
                          "seconds": round(time.time() - t0, 1)})


def hgb(q, cfg):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, learning_rate=cfg["lr"], max_iter=cfg["iter"],
                                         max_leaf_nodes=cfg["leaves"], min_samples_leaf=cfg["msl"],
                                         l2_regularization=cfg.get("l2", 0.0), early_stopping=False,
                                         random_state=SEED)


def fit_hgb(name, feats_name, train_weather, cfg, sub=0.35):
    feats = EXT_FEATURES if feats_name == "ext" else FEATURES
    t0 = time.time()
    rows = []
    rng = np.random.default_rng(SEED)
    for fname, s, e in FOLDS:
        tr_tab = table(train_weather)
        tr, _ = fold_masks(tr_tab, s, e)
        idx = np.where(tr)[0]
        idx = idx[rng.random(len(idx)) < sub]          # random subset of (hour, lead) rows: same hours, fewer copies
        trd = tr_tab.iloc[idx]
        models = [hgb(q, cfg).fit(trd[feats], trd["y"]) for q in (0.1, 0.5, 0.9)]
        for ev in ["obs", "hrrr"]:
            vt = table(ev)
            _, va = fold_masks(vt, s, e)
            v = vt[va]
            p = np.sort(np.column_stack([m.predict(v[feats]) for m in models]), axis=1)
            rows.append(pd.DataFrame({"y": v["y"].values, "low": p[:, 0], "mid": p[:, 1], "high": p[:, 2],
                                      "lead_hours": v["lead_hours"].values, "target_utc": v["target_utc"].values,
                                      "fold": fname, "eval_weather": ev}))
    oof = pd.concat(rows, ignore_index=True)
    oof.to_pickle(f"results/oof/{name}.pkl")
    summarize(name, oof, {"algo": "HGB-quantile x3", "features": feats_name, "train_weather": train_weather,
                          "params": json.dumps(cfg), "seconds": round(time.time() - t0, 1)})


CFGS = {
    "c1": {"lr": 0.05, "iter": 300, "leaves": 31, "msl": 50},
    "c2": {"lr": 0.05, "iter": 600, "leaves": 31, "msl": 50},
    "c3": {"lr": 0.05, "iter": 400, "leaves": 63, "msl": 200, "l2": 1.0},
    "c4": {"lr": 0.1, "iter": 300, "leaves": 15, "msl": 100},
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--cfg", default="c1")
    ap.add_argument("--feats", default="ext")
    ap.add_argument("--train", default="obs")
    a = ap.parse_args()
    if a.stage == "baselines":
        fit_qrf("qrf_starter", 10, 1.0)
        fit_qrf("qrf_tuned_shipped", 2, 0.5)
    elif a.stage == "hgb":
        fit_hgb(f"hgb_{a.feats}_{a.train}_{a.cfg}", a.feats, a.train, CFGS[a.cfg])
