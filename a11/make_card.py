"""Build the model card for a final candidate. usage: python make_card.py <final_name> <cv_name> <widen> <model_name> [offset]"""
import json
import sys
from datetime import datetime, timezone

import pandas as pd
import sklearn

final_name, cv_name, widen, model_name = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
offset = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
meta = json.load(open(f"models/{final_name}.json"))
cal = pd.read_csv("results/calibrated_summary.csv").set_index("name").loc[cv_name]
card = {
    "model_type": "QuantileTriple: 3 x HistGradientBoostingRegressor (loss=quantile, q=0.1/0.5/0.9)",
    "model_name": model_name[:40],
    "notebook": "Final project: fit your range model",
    "range_method": "range_model",
    "range_quantiles": [0.1, 0.9],
    "range_widen": widen,
    "load_input_offset_mw": offset,
    "weather_in_production": "NWS forecast (scraper-weather-forecast)",
    "trained_on": ("HRRR as-issued forecast weather at each lead (dynamical.org course file) + Connecticut load"
                   if meta["train_weather"] == "hrrr" else "Bradley station observations + Connecticut load"),
    "best_params": {k: str(v) for k, v in meta["cfg"].items()},
    "features": meta["features"],
    "train_period": "2023-01-09 to 2026-10-15 (every target hour x leads 1-24, 35% random subset)",
    "selection": "3 expanding chronological folds (2024H2, 2025H1, 2025H2); widen = lowest CRPS with >=80% inside "
                 "on HRRR as-issued validation weather; 2026 not used for selection",
    "validation_crps_mw_folds": round(float(cal["hrrr_crps"]), 1),
    "validation_inside_pct_folds": round(float(cal["hrrr_coverage"]), 1),
    "validation_width_mw_folds": round(float(cal["hrrr_width"]), 1),
    "sklearn_version": sklearn.__version__,
    "code": "github.com/OPIM5512-lpv25002/energy-forecasting (cloud_function/forecast-24h/range_models.py)",
    "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
path = f"models/{final_name}_card.json"
json.dump(card, open(path, "w"), indent=1)
print(path)
print(json.dumps(card, indent=1)[:1500])
