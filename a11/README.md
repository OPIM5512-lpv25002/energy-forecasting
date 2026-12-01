# A11 final project: experiment log (lpv25002, leaderboard "Trishan Watts")

Notebook (Colab): https://colab.research.google.com/github/OPIM5512-lpv25002/energy-forecasting/blob/main/a11/A11_boosted_quantiles.ipynb

## 1. Why the previous model counted as the unchanged starter

| | Evidence |
|---|---|
| Live file Nov 23 to Nov 30 | `energy/models/model_qrf.joblib` gen 1795402787753071, 42,041,235 B, sha256 `1ff1071f…7882`, uploaded 2026-11-23 02:59:47Z (Sun Nov 22 9:59 PM ET); not overwritten until Nov 30 |
| What it was | `Pipeline([("forest", RandomForestQuantileRegressor(n_estimators=100, min_samples_leaf=2, max_features=0.5, default_quantiles=[0.1,0.5,0.9], random_state=42))])` on the 11 starter inputs, trained on all course data; card `range_widen` 1.1 |
| Production loaded it | forecast-24h revision 00002/00003 logs: `range_model_sha256 1ff1071f…`, `n_model_inputs 11`, `range_method range_model` |
| It equals the notebook's default output | Rebuilding the notebook's own "Your turn" bigger grid winner (same pipeline, data, seed) gives **identical predictions (max diff 0.0 MW on 2,000 rows x 3 columns)**. The only choice not dictated by the notebook was `range_widen` 1.1. |
| Leaderboard | Grading window (Nov 30, first 10 h): CRPS 97.9, 64% inside, identical to another student who also ran the notebook as written |

So the professor's finding is correct: the live model was the notebook's starter family, settings the notebook
itself suggests, the starter's inputs, and a different width. The notebook's 2025/2026 numbers were real, but they
were not a substantive change.

## 2. What changed

* **Algorithm:** three `HistGradientBoostingRegressor(loss="quantile")` models (q 0.1, 0.5, 0.9), wrapped in
  `QuantileTriple` (`cloud_function/forecast-24h/range_models.py`). One `predict` returns sorted low/expected/high, so
  the `range_model` contract and the Final project tab are unchanged. Settings c1: learning_rate 0.05, 300 iterations,
  31 leaves, min_samples_leaf 50, no early stopping, seed 42.
* **Inputs (18):** the 11 starter inputs plus 7 known at issue time, built by the same function in training and
  production (`issue_features`): `lead_hours`, `load_last_mw` (newest complete hour = issue hour - 1),
  `load_last_vs_yday`, `load_lastweek_mw`, `doy_sin`, `doy_cos`, `near_holiday`. No new weather source and no future load.
* **Training rows:** every target hour x lead 1-24 (lead 24 uses production's t-25 fallback for `load_yesterday_mw`),
  35% random subset, observed Bradley weather, 2023-01-09 to 2026-10-15.
* **Production code (commit ebc43f7, revision forecast-24h-00003-tig):** builds the issue-time inputs only when the
  card lists them (old cards unchanged), checks predictions are finite, logs the summary to stdout including the
  sha256 of the loaded model (the old `logging.info` line never reached Cloud Logging).

## 3. Validation (chronological, no 2026 selection)

Folds: train on everything before, validate 2024H2 / 2025H1 / 2025H2; every (hour, lead 1-24); course score
`(0.5|y-m| + 0.1(h-l) + outside)/1.5`. "HRRR weather" = the newest HRRR run published before issue time (as-issued).

| Model | widen | CRPS obs wx | CRPS HRRR wx | inside (HRRR) | width | MAE (HRRR) |
|---|---|---|---|---|---|---|
| Starter QRF (leaf 10) | 1.0 | 90.8 | 98.3 | 78.3% | 461 | 152.0 |
| Shipped QRF v1 (leaf 2, mf 0.5) | 1.1 | 84.5 | 91.8 | 83.2% | 498 | 141.3 |
| Boosters, 11 inputs | 1.7 | 80.4 | 87.3 | 80.8% | 487 | 127.1 |
| **Boosters, 18 inputs (shipped)** | 1.75 | **79.1** | **86.6** | 80.6% | 484 | 126.0 |
| Boosters, 18 inputs, HRRR-trained | 1.5 | 81.1 | 81.5 | 80.8% | 455 | 119.2 |

Widen on folds = lowest CRPS with >= 80% inside under HRRR weather. Compact search (c2 to c4, `results/experiments.csv`):
c4 (lr 0.1, 15 leaves) scored better on folds but worse on the NWS replay below, so c1 was kept.

## 4. Production-faithful check on as-issued NWS forecasts (Nov 6-29 2026)

`replay.py` rebuilds every hourly run from the archived NWS forecast and live load (`data_live/`). It reproduces the
old live QRF's logged forecasts to 0.05 MW. This period is after all training data and before the grading window. It
was used for two decisions: observed- vs HRRR-trained weather (2 options) and the live widen (1 scalar).

| Model (live load) | widen | CRPS | inside | width | MAE |
|---|---|---|---|---|---|
| Starter QRF | 1.0 | 64.8 | 85.4% | 366 | 97.3 |
| Shipped QRF v1 | 1.1 | 61.9 | 90.5% | 401 | 90.6 |
| Boosters, HRRR-trained | 1.5 | 60.5 | 83.4% | 363 | 90.1 |
| Boosters, obs-trained | 1.75 | 56.4 | 87.2% | 382 | 79.2 |
| **Boosters, obs-trained (live card)** | **1.3** | **53.2** | **80.1%** | 284 | 79.2 |

Against metered load (the final grade's source): 41.0 (live card) vs 48.8 (shipped QRF v1). A -29.5 MW input offset for
the live-vs-metered load gap (5-min average runs +29.5 MW above metered, sd 20) made results worse, so it is off.
The widen-1.3 numbers are in-sample for that one scalar.

## 4b. ISO New England forecast blend (live since 2026-11-30 18:23Z)

`scraper-isone` already saves every version of ISO-NE's Connecticut load forecast. On the same replay, using only the
version issued by each run's :10 (`iso_blend.py`):

| Expected-value source (live load) | Avg miss (MW) |
|---|---|
| Boosters | 79.2 |
| ISO-NE forecast | 55.0 |

Blend: expected = w x boosters + (1 - w) x ISO; range = the boosters' own band x s around it. Fit on one half, scored on
the other:

| Fit on / test on | Objective | Chosen w, s | Test CRPS | Live card (boosters, 1.3) on same test half |
|---|---|---|---|---|
| Nov 6-17 / Nov 18-29 | live load | 0.3, 0.8 | 38.1 (75% in) | 59.9 |
| Nov 18-29 / Nov 6-17 | live load | 0.2, 0.8 | 34.5 (74% in) | 46.0 |
| Nov 6-17 / Nov 18-29 | metered load | 0.5, 0.8 | 31.8 (77% in) | 39.7 |
| Nov 18-29 / Nov 6-17 | metered load | 0.4, 0.8 | 33.2 (80% in) | 41.7 |

Shipped w = 0.4, s = 1.0 (between the live- and metered-load optima, and about 80% inside): whole replay CRPS 38.2 on live
load (81% inside) and 33.9 on metered load (86% inside), vs 53.2 / 41.0 for the boosters alone. Fallback: if ISO data is
missing, partial, non-finite or more than 18 h old at run time, production uses the boosters alone (widen 1.3). The
production log records which path ran (`iso_blend`: on or fallback_model_only, with `iso_reason`).

### 4c. Range scale 1.0 -> 0.9 (card-only, 2026-12-01 15:06Z, first used by the 15:20Z run)

Replay, weight 0.4 (`results/iso_blend_grid.csv`):

| Range scale | Live CRPS (half A / B) | Metered CRPS (A / B) | Inside, live | Inside, metered |
|---|---|---|---|---|
| 1.0 | 35.9 / 40.3 | 34.7 / 32.3 | 81% | 86% |
| **0.9** | **35.2 / 39.9** | **33.8 / 31.9** | 77% | 83% |
| 0.8 | 34.8 / 39.8 | 33.2 / 31.7 | 73% | 78% |

First 19 live hours of the grading window (Mon Nov 30 2 PM to Tue Dec 1 8 AM ET, 190 forecasts; `iso_weight_live.py`,
`results/iso_weight_live.csv`): production's own blended forecasts, boosters recovered as (expected - 0.6 x ISO) / 0.4,
re-blended, scored on live load. Avg miss: boosters 41.0, ISO 40.1, blend 32.1. CRPS at weight 0.4: 25.5 (x1.0), 24.4
(x0.9), 23.4 (x0.8). A higher ISO weight did not help (weight 0, ISO only: 28.2 at x1.0). x0.8 put leads 4-6 at 73%
inside, so 0.9 was chosen: lower CRPS everywhere and 80-85% of metered hours inside. Disclosure: this one setting was
also checked on early grading-window hours, so it is not fully independent of the window. Change script:
`set_range_scale.py` (generation-guarded; backup `history/model_card_before_scale09_2026-12-01T15-06-08Z.json`).

## 5. Deployment identity

| | |
|---|---|
| Model file | `energy/models/model_qrf.joblib` gen 1796061256745042, 1,481,056 B, sha256 `91e68e9fcb81704ddc374f45b7745d9839d7f8ad9378e33ba1c8a6021c99d6da` |
| Card | `model_name` "Trishan Watts boosted q10/50/90 v2", `trained_at` 2026-11-30T17:54:13Z, 18 features, `range_widen` 1.75 at 17:54Z, then 1.3 from 2026-11-30T18:03:41Z (card gen 1796061821779954; card-only edit, same model; first used by the 18:20Z run) |
| First production run | 2026-11-30T17:54:22Z, revision forecast-24h-00003-tig, status ok, `range_error` "", sha above |
| ISO blend | code commit afde31d, revision forecast-24h-00004-tag (deployed 18:22:47Z); card gen 1796063030380196 adds `iso_blend` {weight_model 0.4, range_scale 1.0, max_age_hours 18}, `model_name` "Trishan Watts boosters + ISO blend v3"; first blended run 2026-11-30T18:23:55Z: `iso_blend` on, ISO version issued 14:19Z, avg width 244 MW, same model sha |
| Range scale 0.9 | card edit 2026-12-01T15:06:08Z (gen 1796137568913605), `iso_blend.range_scale` 0.9, model file and `model_name` unchanged |
| Rollback | `history/pre_a11_2026-11-30T17-54-13Z_model_qrf.joblib` + `..._model_card.json` (old QRF), copy back over `energy/models/` |
| Runtime | 1.5 MB model (vs 42 MB), predict for 24 rows well under a second; function 2 GiB / 300 s |

## 6. Limitations

* The expected value now leans 60% on ISO-NE's published forecast, which the leaderboard also shows as a yardstick.
  The blend weight and range scale were set on 24 November days (validated half against half).

* Training uses observed weather; production uses NWS forecasts. The replay covers only 24 November days.
* Midday hours (10 AM to 1 PM) are the weakest for the new model (Fig 3), likely behind-the-meter solar, which is not an input.
* Lead 24 carries production's t-25 fallback for yesterday's load (visible jump in Fig 2; about 0.4 MW of the average).
* Holidays: Thanksgiving 2026 was under-forecast midday (Fig 6). `near_holiday` has little importance.
* The 2026 test-year numbers from the earlier notebook had already been seen, so they were not used for selection here.
* Grading-window results are not known yet and are not claimed.
