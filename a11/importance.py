"""Permutation importance of the new model (Fig 5): fold-3 refit (train before 2025-07, score 3,000 rows of 2025H2,
observed weather, every lead), scored with the course CRPS at widen 1.75. Writes results/permutation_importance.csv."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from a11_data import EXT_FEATURES, crps, fold_masks, widen_range
from range_models import QuantileTriple
from run_experiments import CFGS, SEED, hgb

tab = pd.read_pickle("data/expanded_obs.pkl").reset_index(drop=True)
tr, va = fold_masks(tab, "2025-07-01", "2026-01-01")
rng = np.random.default_rng(SEED)
trd = tab[tr & (rng.random(len(tab)) < 0.35)]
cfg = CFGS["c1"]
m3 = QuantileTriple(hgb(0.1, cfg), hgb(0.5, cfg), hgb(0.9, cfg), EXT_FEATURES).fit(trd, trd["y"])
sample = tab[va].sample(3000, random_state=SEED)


def neg_crps(est, X, y):
    p = widen_range(est.predict(X), 1.75)
    return -float(np.mean(crps(y, p[:, 0], p[:, 1], p[:, 2])))


imp = permutation_importance(m3, sample[EXT_FEATURES], sample["y"], scoring=neg_crps, n_repeats=3, random_state=SEED)
s = pd.Series(imp.importances_mean, index=EXT_FEATURES).sort_values()
s.to_csv("results/permutation_importance.csv")
print(s.round(1).to_string())
