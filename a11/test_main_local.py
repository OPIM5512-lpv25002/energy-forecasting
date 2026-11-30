"""Run the fork's real run_once() against a fake bucket made of downloaded production files."""
import io, json, sys, types, os
import numpy as np, pandas as pd
FN = "../cloud_function/forecast-24h"
sys.path.insert(0, FN)
import main
from datetime import datetime, timezone


class FixedNow(datetime):
    """Pin the issue time to the last hour the archived data_live/ files cover (2026-11-30 17:20 UTC)."""
    @classmethod
    def now(cls, tz=None):
        return datetime.fromisoformat(os.environ.get("FAKE_NOW", "2026-11-30T17:20:00+00:00"))


main.datetime = FixedNow

class Blob:
    def __init__(s, store, key): s.store, s.key = store, key
    def exists(s): return s.key in s.store
    def download_as_bytes(s): return s.store[s.key]
    def download_as_text(s): return s.store[s.key].decode()
    def upload_from_string(s, data, content_type=None): s.store[s.key] = data.encode() if isinstance(data, str) else data
class Bucket:
    def __init__(s, store): s.store = store
    def blob(s, k): return Blob(s.store, k)

def store(card_path, model_path):
    a = "data_live/"
    st = {"energy/models/model.joblib": b"x",
          "energy/models/model_card.json": open(card_path, "rb").read(),
          "energy/models/model_qrf.joblib": open(model_path, "rb").read(),
          "energy/datasets/bdl_weather_forecast_master.csv": open(a + "bdl_weather_forecast_master.csv", "rb").read(),
          "energy/datasets/ct_load_5min_hourly_master.csv": open(a + "ct_load_5min_hourly_master.csv", "rb").read()}
    if os.environ.get("NO_ISO") != "1":
        st["energy/datasets/isone_ct_forecast_master.csv"] = open(a + "isone_ct_forecast_master.csv", "rb").read()
    return st

class Dummy:   # stand-in for the Lab 5 model.joblib (only its expected value is used when range fails)
    def predict(self, X): return np.full(len(X), 3000.0)
main.joblib_load_orig = main.joblib.load
def fake_load(f):
    b = f.getvalue()
    return Dummy() if b == b"x" else main.joblib_load_orig(io.BytesIO(b))
main.joblib.load = fake_load

for card, model in [(sys.argv[1], sys.argv[2])]:
    st = store(card, model)
    main.storage = types.SimpleNamespace(Client=lambda project=None: types.SimpleNamespace(bucket=lambda n: Bucket(st)))
    r = main.run_once(dry_run=False)
    print(json.dumps(r)[:900])
    out = pd.read_csv(io.BytesIO(st["energy/forecasts/latest.csv"]))
    if os.environ.get("OUT_CSV"):
        out.to_csv(os.environ["OUT_CSV"], index=False)
    q = out[["predicted_low_mw", "predicted_load_mw", "predicted_high_mw"]].to_numpy()
    print("rows", len(out), "finite", bool(np.isfinite(q).all()), "ordered", bool((q[:, 0] <= q[:, 1]).all() and (q[:, 1] <= q[:, 2]).all()),
          "methods", out.range_method.unique().tolist())
