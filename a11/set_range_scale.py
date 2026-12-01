"""Card-only change: iso_blend.range_scale 1.0 -> 0.9 (same model file, code and model_name). Backed up, generation-guarded."""
import json
from datetime import datetime, timezone
from google.cloud import storage
b = storage.Client(project="energy-lpv25002-f26").bucket("energy-lpv25002-f26")
blob = b.blob("energy/models/model_card.json"); blob.reload(); gen = blob.generation
card = json.loads(blob.download_as_text())
assert card["trained_at"] == "2026-11-30T17:54:13Z" and card["iso_blend"]["range_scale"] == 1.0 and card["iso_blend"]["weight_model"] == 0.4, card.get("iso_blend")
stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
b.copy_blob(blob, b, f"energy/models/history/model_card_before_scale09_{stamp}.json")
card["iso_blend"]["range_scale"] = 0.9
card["iso_blend_note"] += (" 2026-12-01: range_scale 1.0 -> 0.9. Lower CRPS at 0.9 than 1.0 in both replay halves (live and metered load) "
                           "and on the first 19 live hours at every lead; replay coverage at 0.9: 80-85% on metered load.")
card["card_updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
text = json.dumps(card, indent=1)
blob.upload_from_string(text, content_type="application/json", if_generation_match=gen)
b.blob(f"energy/models/history/model_card_scale09_{stamp}.json").upload_from_string(text, content_type="application/json")
blob.reload()
print("card gen", gen, "->", blob.generation, "| iso_blend", card["iso_blend"], "| model_name", card["model_name"], "| backup history/model_card_before_scale09_" + stamp + ".json")
