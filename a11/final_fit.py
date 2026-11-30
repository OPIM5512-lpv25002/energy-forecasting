"""Fit a shippable QuantileTriple on ALL course data (2023 to Oct 15 2026), as the notebook's Part 7 does."""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

from a11_data import EXT_FEATURES, FEATURES
from range_models import QuantileTriple
from run_experiments import CFGS, SEED, hgb

os.makedirs("models", exist_ok=True)


def fit_final(feats_name, train_weather, cfg_name, sub=0.35):
    feats = EXT_FEATURES if feats_name == "ext" else FEATURES
    tab = pd.read_pickle(f"data/expanded_{train_weather}.pkl").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    tab = tab[rng.random(len(tab)) < sub]
    cfg = CFGS[cfg_name]
    t0 = time.time()
    m = QuantileTriple(low=hgb(0.1, cfg), mid=hgb(0.5, cfg), high=hgb(0.9, cfg), features=feats).fit(tab, tab["y"])
    name = f"final_{feats_name}_{train_weather}_{cfg_name}"
    path = f"models/{name}.joblib"
    joblib.dump(m, path, compress=3)
    meta = {"name": name, "rows": int(len(tab)), "fit_seconds": round(time.time() - t0, 1),
            "bytes": os.path.getsize(path), "cfg": cfg, "features": feats, "train_weather": train_weather,
            "train_period": f"{tab['target_utc'].min()} to {tab['target_utc'].max()}"}
    json.dump(meta, open(f"models/{name}.json", "w"), indent=1, default=str)
    print(json.dumps(meta, default=str)[:400])
    return m


if __name__ == "__main__":
    fit_final(sys.argv[1], sys.argv[2], sys.argv[3])
