"""Choose range_widen per candidate on pooled out-of-fold predictions (2024H2 + 2025), never on 2026.

Rule (same spirit as the course notebook): lowest CRPS among widens that keep >= 80% inside on the CALIBRATION weather.
Calibration weather = HRRR as-issued (forecast weather at the right horizon), because live inputs are forecasts and the
notebook's observed-weather calibration gave 84% in backtest but 64% live in the grading window.
"""
import sys

import numpy as np
import pandas as pd

from a11_data import score, widen_range

WIDENS = np.round(np.arange(0.9, 2.31, 0.05), 2)


def calib(name, calib_weather="hrrr", target=80.0):
    oof = pd.read_pickle(f"results/oof/{name}.pkl")
    out = {}
    tab = []
    for w in WIDENS:
        row = {"widen": w}
        for ev, g in oof.groupby("eval_weather"):
            s = score(widen_range(g[["low", "mid", "high"]].to_numpy(), w), g["y"])
            row.update({f"{ev}_{k}": v for k, v in s.items()})
        tab.append(row)
    tab = pd.DataFrame(tab)
    ok = tab[tab[f"{calib_weather}_coverage"] >= target]
    best = (ok if len(ok) else tab).sort_values(f"{calib_weather}_crps").iloc[0]
    free = tab.sort_values(f"{calib_weather}_crps").iloc[0]
    return tab, best, free


if __name__ == "__main__":
    names = sys.argv[1:]
    rows = []
    for n in names:
        tab, best, free = calib(n)
        r = {"name": n, "widen": best["widen"]}
        for k in ["hrrr_crps", "hrrr_coverage", "hrrr_width", "hrrr_mae", "obs_crps", "obs_coverage", "obs_width"]:
            r[k] = round(best[k], 1)
        r["unconstrained_best_widen"] = free["widen"]
        r["unconstrained_hrrr_crps"] = round(free["hrrr_crps"], 1)
        r["unconstrained_hrrr_cov"] = round(free["hrrr_coverage"], 1)
        rows.append(r)
    res = pd.DataFrame(rows)
    print(res.to_string())
    res.to_csv("results/calibrated_summary.csv", index=False)
