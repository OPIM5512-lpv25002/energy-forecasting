"""Stage, verify and ship a QuantileTriple range model to the energy project.

  python ship_a11.py stage <model.joblib> <widen> "<model name>"  -> uploads to energy/models/staging/, then runs the
                                                                    deployed forecast-24h code locally (dry run) on it
  python ship_a11.py live  <model.joblib> <widen> "<model name>"  -> backs up the live model+card to history/, uploads
                                                                    the new pair, triggers forecast-24h-hourly (exit
                                                                    code checked) and checks the fresh latest.csv
Rollback: copy energy/models/history/pre_a11_<stamp>_model_qrf.joblib and ..._model_card.json back over
energy/models/model_qrf.joblib and model_card.json, then run the scheduler job.
"""
import hashlib
import importlib
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from google.cloud import storage

PROJECT = BUCKET = "energy-lpv25002-f26"
FN_DIR = os.path.abspath("../energy-forecasting/cloud_function/forecast-24h")
GCLOUD = os.path.join(os.environ["LOCALAPPDATA"], "gcloud-sdk", "google-cloud-sdk", "bin", "gcloud.cmd")


def make_card(model, widen, name, sha, meta):
    return {"model_type": "QuantileTriple: HistGradientBoostingRegressor(loss=quantile) x3 (q0.1, q0.5, q0.9)",
            "model_name": name[:40],
            "notebook": "Final project: fit your range model",
            "range_method": "range_model",
            "range_quantiles": [0.1, 0.9],
            "range_widen": float(widen),
            "weather_in_production": "NWS forecast (scraper-weather-forecast)",
            "trained_on": "Bradley station observations + Connecticut load, every (hour, lead 1-24) pair",
            "best_params": {k: str(v) for k, v in meta["cfg"].items()},
            "features": list(model.features),
            "train_period": "2023-01-09 to 2026-10-15 (UTC target hours)",
            "validation": meta.get("validation", {}),
            "artifact_sha256": sha,
            "code": "github.com/OPIM5512-lpv25002/energy-forecasting (forecast-24h + range_models.py)",
            "sklearn_version": "1.6.1",
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def local_dry_run(model_key, card_key):
    os.environ.update({"PROJECT_ID": PROJECT, "GCS_BUCKET": BUCKET, "ENERGY_PREFIX": "energy", "HOURS_AHEAD": "24"})
    sys.path.insert(0, FN_DIR)
    main = importlib.import_module("main")
    main.QRF_MODEL_KEY, main.CARD_KEY = model_key, card_key
    t0 = time.time()
    res = main.run_once(dry_run=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def run(mode, path, widen, name):
    meta = json.load(open(path.replace(".joblib", ".json")))
    model = joblib.load(path)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    card = make_card(model, widen, name, sha, meta)
    bucket = storage.Client(project=PROJECT).bucket(BUCKET)
    if mode == "stage":
        bucket.blob("energy/models/staging/model_qrf.joblib").upload_from_filename(path)
        bucket.blob("energy/models/staging/model_card.json").upload_from_string(json.dumps(card, indent=1))
        res = local_dry_run("energy/models/staging/model_qrf.joblib", "energy/models/staging/model_card.json")
        print(json.dumps(res, indent=1))
        ok = (res.get("status") == "ok" and res.get("range_method") == "range_model" and not res.get("range_error")
              and res.get("range_model_sha256") == sha)
        print("STAGE OK" if ok else "STAGE FAILED")
        return ok
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    for key in ["model_qrf.joblib", "model_card.json"]:
        bucket.copy_blob(bucket.blob("energy/models/" + key), bucket, f"energy/models/history/pre_a11_{stamp}_{key}")
    stamp2 = card["trained_at"].replace(":", "-")
    bucket.blob("energy/models/model_qrf.joblib").upload_from_filename(path)
    bucket.blob("energy/models/model_card.json").upload_from_string(json.dumps(card, indent=1),
                                                                     content_type="application/json")
    bucket.blob(f"energy/models/history/model_qrf_{stamp2}.joblib").upload_from_filename(path)
    bucket.blob(f"energy/models/history/model_card_{stamp2}.json").upload_from_string(json.dumps(card, indent=1))
    json.dump(card, open(f"results/shipped_card_{stamp2}.json", "w"), indent=1)
    print("uploaded; backup = energy/models/history/pre_a11_" + stamp + "_*")
    started = datetime.now(timezone.utc)
    r = subprocess.run([GCLOUD, "scheduler", "jobs", "run", "forecast-24h-hourly", "--location=us-central1",
                        f"--project={PROJECT}"], capture_output=True, text=True)
    if r.returncode != 0:
        print("SCHEDULER TRIGGER FAILED (exit", r.returncode, "):", r.stderr[-500:])
        return False
    print("scheduler trigger accepted (exit 0); waiting for a fresh latest.csv")
    blob = bucket.blob("energy/forecasts/latest.csv")
    for _ in range(24):
        time.sleep(15)
        blob.reload()
        if blob.updated > started:
            break
    else:
        print("NO FRESH FORECAST after 6 minutes")
        return False
    df = pd.read_csv(io.BytesIO(blob.download_as_bytes()))
    t = pd.to_datetime(df["target_hour_utc"], utc=True)
    v = df[["predicted_low_mw", "predicted_load_mw", "predicted_high_mw"]].to_numpy()
    checks = {"rows_24": len(df) == 24, "future": bool((t > started).all()),
              "hourly": bool((t.diff().dropna() == pd.Timedelta("1h")).all()),
              "finite": bool(np.isfinite(v).all()), "ordered": bool(((v[:, 0] <= v[:, 1]) & (v[:, 1] <= v[:, 2])).all()),
              "range_model": bool((df["range_method"] == "range_model").all()),
              "new_version": bool((df["model_version"] == card["trained_at"]).all())}
    print(df.head(3).to_string())
    print("avg width", round(float((v[:, 2] - v[:, 0]).mean()), 1), "| checks", checks)
    return all(checks.values())


if __name__ == "__main__":
    sys.exit(0 if run(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]) else 1)
