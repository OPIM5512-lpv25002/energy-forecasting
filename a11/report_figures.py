"""Appendix figures for the A11 report, from saved results only (no refits). Writes figures/report_fig*.png.

Fig 1  chronological folds (2024H2, 2025H1, 2025H2): starter QRF vs shipped QRF v1 vs new boosters
Fig 2  NWS as-issued replay (Nov 6-29 2026, production-faithful): CRPS by lead
Fig 3  same replay: CRPS by Connecticut hour of day
Fig 4  range_widen on the replay: coverage and CRPS (why the live card uses 1.3)
Fig 5  permutation importance of the new model (fold-3 refit, 2025H2)
Fig 6  one replay week: 12-hour-ahead band, new model vs actual load
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from a11_data import score, widen_range

os.makedirs("figures", exist_ok=True)
NEW, QRF, STARTER, INK, GRID, MUTED = "#257de0", "#f47230", "#00b894", "#333333", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})
W_FOLD, W_LIVE, W_QRF = 1.75, 1.3, 1.1
LOCAL = "America/New_York"
summary = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png", dpi=200)
    plt.close(fig)


def rescale(df, w_from, w_to):
    """Change a band's widen without refitting (same math as forecast-24h)."""
    f = w_to / w_from
    out = df.copy()
    out["low"] = df["mid"] - f * (df["mid"] - df["low"])
    out["high"] = df["mid"] + f * (df["high"] - df["mid"])
    return out


# ---------- Fig 1: folds ----------
fold_models = [("Starter QRF (leaf 10, widen 1.0)", "qrf_starter", 1.0, STARTER),
               ("Shipped QRF v1 (leaf 2, widen 1.1)", "qrf_tuned_shipped", W_QRF, QRF),
               (f"New: 3 quantile boosters (widen {W_FOLD})", "hgb_ext_obs_c1", W_FOLD, NEW)]
fig, ax = plt.subplots(figsize=(7.2, 3.3))
x = np.arange(2)
for i, (label, name, w, color) in enumerate(fold_models):
    o = pd.read_pickle(f"results/oof/{name}.pkl")
    vals = []
    for ev in ["obs", "hrrr"]:
        g = o[o["eval_weather"] == ev]
        s = score(widen_range(g[["low", "mid", "high"]].to_numpy(), w), g["y"])
        vals.append(s)
        summary[f"fold_{name}_{ev}"] = {k: round(v, 1) for k, v in s.items()}
    bars = ax.bar(x + (i - 1) * 0.26, [v["crps"] for v in vals], 0.24, color=color, label=label)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v['crps']:.1f}\n{v['coverage']:.0f}% in",
                ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(x, ["Observed weather", "HRRR as-issued forecast weather"])
ax.set_ylabel("CRPS (MW), lower is better")
ax.set_ylim(0, 125)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=7.5)
ax.set_title("Fig 1. Chronological folds 2024H2-2025H2, every hour x lead 1-24 (2026 not used)", loc="left", fontsize=9)
save(fig, "report_fig1_folds")

# ---------- Replay data (production-faithful NWS) ----------
r = pd.read_pickle("results/replay_figures.pkl")
# the 'new' rows were stored at widen 1.75: confirm, then rescale to the live 1.3
new = r[r["model"] == "new"]
cov175 = score(new[["low", "mid", "high"]].to_numpy()[new["y_live"].notna().to_numpy()], new["y_live"].dropna())["coverage"]
assert abs(cov175 - 87.2) < 0.6, cov175
r = pd.concat([r[r["model"] != "new"], rescale(new, W_FOLD, W_LIVE)])
r = r.dropna(subset=["y_live"]).copy()
r["crps"] = (0.5 * (r["y_live"] - r["mid"]).abs() + 0.1 * (r["high"] - r["low"])
             + (r["low"] - r["y_live"]).clip(lower=0) + (r["y_live"] - r["high"]).clip(lower=0)) / 1.5
r["hour_local"] = pd.DatetimeIndex(r["target_utc"]).tz_convert(LOCAL).hour
labels = {"starter": ("Starter QRF", STARTER), "qrf": ("Shipped QRF v1 (widen 1.1)", QRF),
          "new": (f"New boosters (widen {W_LIVE})", NEW)}
for m, g in r.groupby("model"):
    summary[f"replay_{m}_live"] = {k: round(v, 1) for k, v in score(g[["low", "mid", "high"]].to_numpy(), g["y_live"]).items()}
    gm = g.dropna(subset=["y_metered"])
    summary[f"replay_{m}_metered"] = {k: round(v, 1) for k, v in score(gm[["low", "mid", "high"]].to_numpy(), gm["y_metered"]).items()}

# ---------- Fig 2-3 ----------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for m in ["starter", "qrf", "new"]:
    g = r[r["model"] == m]
    label, color = labels[m]
    by_lead = g.groupby("lead_hours")["crps"].mean()
    axes[0].plot(by_lead.index, by_lead.values, color=color, label=label)
    axes[0].text(24.4, by_lead.values[-1], f"{g['crps'].mean():.1f}", color=color, fontsize=7.5, va="center")
    by_hour = g.groupby("hour_local")["crps"].mean()
    axes[1].plot(by_hour.index, by_hour.values, color=color, label=label)
axes[0].set_xlabel("hours ahead (lead)")
axes[0].set_ylabel("CRPS (MW), live load")
axes[0].set_title("Fig 2. By lead (label = overall mean)", loc="left", fontsize=9)
axes[1].set_xlabel("Connecticut hour of day")
axes[1].set_title("Fig 3. By hour of day", loc="left", fontsize=9)
axes[1].legend(frameon=False, fontsize=7)
fig.suptitle("Production-faithful replay on as-issued NWS forecasts, Nov 6-29 2026 (before the grading window)",
             x=0.01, ha="left", fontsize=9)
save(fig, "report_fig2_3_replay")

# ---------- Fig 4: widen on the replay ----------
g = r[r["model"] == "new"]
ws = np.round(np.arange(1.0, 2.01, 0.05), 2)
rows = []
for w in ws:
    gg = rescale(g, W_LIVE, w)
    s_live = score(gg[["low", "mid", "high"]].to_numpy(), gg["y_live"])
    gm = gg.dropna(subset=["y_metered"])
    s_met = score(gm[["low", "mid", "high"]].to_numpy(), gm["y_metered"])
    rows.append({"widen": w, "cov_live": s_live["coverage"], "crps_live": s_live["crps"],
                 "cov_metered": s_met["coverage"], "crps_metered": s_met["crps"]})
wt = pd.DataFrame(rows)
wt.to_csv("results/replay_widen_table.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
axes[0].plot(wt["widen"], wt["cov_live"], color=NEW, label="live load")
axes[0].plot(wt["widen"], wt["cov_metered"], color=MUTED, label="metered load")
axes[0].axhline(80, color=INK, linewidth=1, linestyle="--")
axes[0].set_title("Fig 4a. Hours inside the range (%)", loc="left", fontsize=9)
axes[0].legend(frameon=False, fontsize=7)
axes[1].plot(wt["widen"], wt["crps_live"], color=NEW, label="live load")
axes[1].plot(wt["widen"], wt["crps_metered"], color=MUTED, label="metered load")
axes[1].set_title("Fig 4b. CRPS (MW)", loc="left", fontsize=9)
for ax in axes:
    ax.axvline(W_LIVE, color=NEW, linewidth=1, linestyle=":")
    ax.axvline(W_FOLD, color=MUTED, linewidth=1, linestyle=":")
    ax.set_xlabel("range_widen (dotted: 1.3 live card, 1.75 fold rule)")
save(fig, "report_fig4_widen")

# ---------- Fig 5: permutation importance ----------
imp = pd.read_csv("results/permutation_importance.csv", index_col=0).iloc[:, 0].sort_values()
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.barh(imp.index, imp.values, color=NEW)
ax.set_xlabel("CRPS gets worse by (MW) when this input is shuffled")
ax.set_title("Fig 5. Permutation importance, new model (fold-3 refit, scored on 2025H2)", loc="left", fontsize=9)
save(fig, "report_fig5_importance")

# ---------- Fig 6: one replay week, 12 h ahead ----------
wk = r[(r["model"] == "new") & (r["lead_hours"] == 12)].copy()
wk["t"] = pd.DatetimeIndex(wk["target_utc"]).tz_convert(LOCAL)
wk = wk[(wk["t"] >= pd.Timestamp("2026-11-20", tz=LOCAL)) & (wk["t"] < pd.Timestamp("2026-11-27", tz=LOCAL))].sort_values("t")
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.fill_between(wk["t"], wk["low"], wk["high"], color=NEW, alpha=0.25, linewidth=0, label="new model range (12 h ahead)")
ax.plot(wk["t"], wk["mid"], color=NEW, linewidth=1.5, label="expected")
ax.plot(wk["t"], wk["y_live"], color=INK, linewidth=1.5, label="actual (live load)")
inside = ((wk["y_live"] >= wk["low"]) & (wk["y_live"] <= wk["high"])).mean()
ax.set_title(f"Fig 6. Nov 20-26 2026, NWS replay, 12 hours ahead: {inside:.0%} of hours inside", loc="left", fontsize=9)
ax.set_ylabel("Connecticut load (MW)")
ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=3)
save(fig, "report_fig6_week")

json.dump(summary, open("results/report_numbers.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
