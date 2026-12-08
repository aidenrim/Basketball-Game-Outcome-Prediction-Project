import math
import os

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(SCRIPT_DIR, "results")
RNG = np.random.default_rng(42)

ts = pd.read_csv(os.path.join(OUT_DIR, "ts_test_predictions.csv"), parse_dates=["gameDate"])
cnn = pd.read_csv(os.path.join(REPO_ROOT, "CNN", "results", "cnn_test_predictions.csv"))
if "gameId" in cnn.columns and "gameId" in ts.columns:
    cnn["gameId"] = cnn["gameId"].astype(str)
    cnn = pd.DataFrame({"gameId": ts["gameId"].astype(str)}).merge(cnn, on="gameId", how="left")
    if cnn["home_win_prob"].isna().any():
        raise ValueError("Some test games have no CNN prediction; rerun CNN/predict_nba.py, then TimeSeries/ts_nba.py")
elif len(cnn) != len(ts):
    raise ValueError(f"CNN has {len(cnn)} rows, time series has {len(ts)}; rerun both scripts")

y = (ts["actual_margin"] > 0).astype(int).values
models = {"Time series AR": ts["p_home_win"].values, "CNN": cnn["home_win_prob"].values}


def season(t):
    return f"{t.year - 1}-{str(t.year)[2:]}" if t.month < 8 else f"{t.year}-{str(t.year + 1)[2:]}"


tier_rows = []
for name, p in models.items():
    fav_p = np.maximum(p, 1 - p)
    fav_won = (p >= 0.5) == (y == 1)
    tiers = pd.cut(fav_p, [0.5, 0.6, 0.7, 0.8, 1.0], include_lowest=True,
                   labels=["50-60%", "60-70%", "70-80%", "80%+"])
    g = pd.DataFrame({"tier": tiers, "fav_p": fav_p, "fav_won": fav_won}).groupby("tier", observed=False)
    for tier, grp in g:
        tier_rows.append({"model": name, "favorite_confidence": tier, "games": len(grp),
                          "avg_predicted": grp.fav_p.mean(), "favorite_win_rate": grp.fav_won.mean()})
tiers_df = pd.DataFrame(tier_rows)
tiers_df.to_csv(os.path.join(OUT_DIR, "accuracy_by_confidence.csv"), index=False)

seasons = ts["season"] if "season" in ts.columns else ts["gameDate"].apply(season)
season_rows = []
for s in sorted(seasons.unique()):
    mask = (seasons == s).values
    row = {"season": s, "games": int(mask.sum()), "home_win_rate": y[mask].mean()}
    for name, p in models.items():
        row[f"acc_{name}"] = np.mean((p[mask] >= 0.5) == (y[mask] == 1))
    season_rows.append(row)
season_df = pd.DataFrame(season_rows)
season_df.to_csv(os.path.join(OUT_DIR, "accuracy_by_season.csv"), index=False)

correct_ts = (models["Time series AR"] >= 0.5) == (y == 1)
correct_cnn = (models["CNN"] >= 0.5) == (y == 1)
b = int(np.sum(correct_ts & ~correct_cnn))
c = int(np.sum(~correct_ts & correct_cnn))
chi2 = (abs(b - c) - 1) ** 2 / (b + c) if b + c > 0 else 0.0
p_mcnemar = math.erfc(math.sqrt(chi2 / 2))


def log_loss(p, yy):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))


n = len(y)
acc_diff, ll_diff = [], []
for _ in range(5000):
    idx = RNG.integers(0, n, n)
    acc_diff.append(correct_ts[idx].mean() - correct_cnn[idx].mean())
    ll_diff.append(log_loss(models["CNN"][idx], y[idx]) - log_loss(models["Time series AR"][idx], y[idx]))
acc_lo, acc_hi = np.percentile(acc_diff, [2.5, 97.5])
ll_lo, ll_hi = np.percentile(ll_diff, [2.5, 97.5])

sig = pd.DataFrame([
    {"test": "Accuracy difference (AR - CNN)", "estimate": correct_ts.mean() - correct_cnn.mean(),
     "ci95_low": acc_lo, "ci95_high": acc_hi, "p_value": p_mcnemar,
     "note": f"McNemar: AR right/CNN wrong = {b}, CNN right/AR wrong = {c}"},
    {"test": "Log loss improvement (CNN - AR)", "estimate": log_loss(models["CNN"], y) - log_loss(models["Time series AR"], y),
     "ci95_low": ll_lo, "ci95_high": ll_hi, "p_value": np.nan, "note": "paired bootstrap, 5000 resamples"},
])
sig.to_csv(os.path.join(OUT_DIR, "significance_tests.csv"), index=False)

pd.set_option("display.width", 140)
fmt = lambda v: f"{v:.3f}"
print("--- Favorite win rate by model confidence ---")
print(tiers_df.to_string(index=False, float_format=fmt))
print("\n--- Accuracy by season ---")
print(season_df.to_string(index=False, float_format=fmt))
print("\n--- AR vs CNN on the same games ---")
print(sig.to_string(index=False, float_format=fmt))
print(f"\nSaved tables to {OUT_DIR}")
