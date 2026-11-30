"""Read-only: check the newest latest.csv and the matching production log summary."""
import io, json, sys
import numpy as np, pandas as pd
from google.cloud import storage
b = storage.Client(project="energy-lpv25002-f26").bucket("energy-lpv25002-f26")
blob = b.blob("energy/forecasts/latest.csv"); blob.reload()
out = pd.read_csv(io.BytesIO(blob.download_as_bytes()))
card = json.loads(b.blob("energy/models/model_card.json").download_as_text())
q = out[["predicted_low_mw", "predicted_load_mw", "predicted_high_mw"]].to_numpy()
iss = pd.to_datetime(out["issued_at_utc"], utc=True); t = pd.to_datetime(out["target_hour_utc"], utc=True)
checks = {"rows_24": len(out) == 24, "finite": bool(np.isfinite(q).all()),
          "ordered": bool((q[:, 0] <= q[:, 1]).all() and (q[:, 1] <= q[:, 2]).all()),
          "future_hourly": bool((t > iss).all() and (t.diff().dropna() == pd.Timedelta(hours=1)).all()),
          "range_model": bool((out["range_method"] == "range_model").all()),
          "model_version_matches_card": bool((out["model_version"] == card["trained_at"]).all())}
print("latest.csv updated", blob.updated.isoformat(), "issued", out["issued_at_utc"].iloc[0], "card", card["model_name"],
      "| avg width", round(float((q[:, 2] - q[:, 0]).mean()), 1), "|", checks)
sys.exit(0 if all(checks.values()) else 2)
