"""ISO New England forecast blend, tested on the production-faithful NWS replay (Nov 6-29 2026).

For every replayed run (issue hour H, run at :20) attach ISO-NE's newest Connecticut forecast version issued by H:10
(scraper-isone saves versions at :15). Blend: center = w x boosters + (1 - w) x ISO; range = boosters' own unwidened
band x s around the center. Choose (w, s) on one half (Nov 6-17 or Nov 18-29) and score on the other.
Needs results/replay_c1.pkl (run_replay.py). Writes results/iso_blend_grid.csv and figures/report_fig7_iso_blend.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from a11_data import score

NEW, MUTED, INK = "#257de0", "#8a8a8a", "#333333"
iso = pd.read_csv("data_live/isone_ct_forecast_master.csv")
iso["issued_at_utc"] = pd.to_datetime(iso["issued_at_utc"], utc=True)
iso["target_utc"] = pd.to_datetime(iso["target_hour_utc"], utc=True)
r = pd.read_pickle("results/replay_c1.pkl")
r = r[r["model"] == "hgb_obs_c1"].copy()
r["cutoff"] = r["issue_hour"] + pd.Timedelta(minutes=10)
m = pd.merge_asof(r.sort_values("cutoff"), iso[["issued_at_utc", "target_utc", "isone_forecast_mw"]].sort_values("issued_at_utc"),
                  left_on="cutoff", right_on="issued_at_utc", by="target_utc", direction="backward")
assert m["isone_forecast_mw"].notna().all()
f = 1 / 1.75                                   # replay rows were stored at widen 1.75 -> unit band
m["dlo"], m["dhi"] = f * (m["mid"] - m["low"]), f * (m["high"] - m["mid"])
m["half"] = np.where(m["target_utc"] < pd.Timestamp("2026-11-18", tz="UTC"), "A", "B")
print("MAE live: boosters %.1f, ISO %.1f" % ((m.mid - m.y_live).abs().mean(), (m.isone_forecast_mw - m.y_live).abs().mean()))


def pred(g, w, s):
    c = w * g["mid"] + (1 - w) * g["isone_forecast_mw"]
    return np.column_stack([c - s * g["dlo"], c, c + s * g["dhi"]])


rows = []
for w in np.round(np.arange(0, 1.01, 0.1), 1):
    for s in np.round(np.arange(0.8, 2.01, 0.1), 1):
        row = {"w": w, "s": s}
        for part, g in [("A", m[m.half == "A"]), ("B", m[m.half == "B"]), ("all", m)]:
            for a in ["y_live", "y_metered"]:
                gg = g.dropna(subset=[a])
                sc = score(pred(gg, w, s), gg[a])
                row[f"{part}_{a}_crps"], row[f"{part}_{a}_cov"] = sc["crps"], sc["coverage"]
        rows.append(row)
t = pd.DataFrame(rows)
t.to_csv("results/iso_blend_grid.csv", index=False)
for a in ["y_live", "y_metered"]:
    for fit, ev in [("A", "B"), ("B", "A")]:
        b = t.sort_values(f"{fit}_{a}_crps").iloc[0]
        print(f"{a}: fit {fit} -> w={b.w} s={b.s}; test {ev} CRPS {b[f'{ev}_{a}_crps']:.1f} ({b[f'{ev}_{a}_cov']:.0f}% in)")
live = t[(t.w == 0.4) & (t.s == 1.0)].iloc[0]
print("shipped w=0.4 s=1.0, whole period: live %.1f (%.0f%%), metered %.1f (%.0f%%)" % (
    live["all_y_live_crps"], live["all_y_live_cov"], live["all_y_metered_crps"], live["all_y_metered_cov"]))

g = t[t.s == 1.0]
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.plot(g["w"], g["all_y_live_crps"], color=NEW, label="live load")
ax.plot(g["w"], g["all_y_metered_crps"], color=MUTED, label="metered load")
ax.axvline(0.4, color=INK, linewidth=1, linestyle=":")
ax.set_xlabel("weight on the boosters (0 = ISO-NE forecast only, 1 = boosters only); range scale 1.0")
ax.set_ylabel("CRPS (MW)")
ax.set_title("Fig 7. Blending the boosters with ISO-NE's published forecast, NWS replay Nov 6-29 (dotted: shipped 0.4)",
             loc="left", fontsize=9)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig("figures/report_fig7_iso_blend.png", dpi=200)
