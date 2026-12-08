import glob
import math
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DATASET_PATH = next((p for p in [os.path.abspath("archive"), os.path.join(REPO_ROOT, "archive"),
                                 os.path.join(SCRIPT_DIR, "archive")] if os.path.exists(p)),
                    os.path.join(REPO_ROOT, "archive"))
OUT_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

CUTOFF_DATE = "2015-10-01"
SEQ_LEN = 10
TRAIN_FRAC = 0.85
VAL_FRAC = 0.15

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Archive directory not found at: {DATASET_PATH}")


def load_csv(pattern):
    matches = sorted(glob.glob(os.path.join(DATASET_PATH, pattern)))
    if not matches:
        raise FileNotFoundError(f"Could not find {pattern} in {DATASET_PATH}")
    print(f"Loaded: {os.path.basename(matches[-1])}")
    return pd.read_csv(matches[-1], low_memory=False)


def find_col(df, candidates, required=True):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")
    return None


def normalize_date_col(df):
    date_col = find_col(df, ["gameDateTimeEst", "gameDateEst", "gameDate", "date"])
    df["gameDate"] = pd.to_datetime(df[date_col], utc=True, format="mixed").dt.tz_localize(None)
    return df


try:
    team_stats = load_csv("TeamStatisticsExtended.csv")
except FileNotFoundError:
    team_stats = load_csv("TeamStatistics.csv")
games = load_csv("Games.csv")

VALID_GAME_TYPES = {
    "Regular Season",
    "Playoffs",
    "Play-in Tournament",
    "NBA Emirates Cup",
    "Emirates NBA Cup",
    "NBA Cup",
}
COVID_SEASONS = {"2019-20", "2020-21"}
MIN_HISTORY = 3


def extract_season_from_game_id(game_ids):
    codes = (
        pd.Series(game_ids, index=getattr(game_ids, "index", None))
        .astype("int64")
        .astype(str)
        .str.zfill(8)
        .str[1:3]
    )
    start_year = 2000 + codes.astype(int)
    end_suffix = ((start_year + 1) % 100).astype(str).str.zfill(2)
    return start_year.astype(str) + "-" + end_suffix


team_stats = normalize_date_col(team_stats)
games = normalize_date_col(games)
games = games[games["gameDate"] >= CUTOFF_DATE].copy()
game_type_col = find_col(games, ["gameType", "game_type"])
games = games[games[game_type_col].isin(VALID_GAME_TYPES)].copy()
game_id_col = find_col(games, ["gameId", "game_id"])
ts_game_id_col = find_col(team_stats, ["gameId", "game_id"])
games["season"] = extract_season_from_game_id(games[game_id_col])
games = games[~games["season"].isin(COVID_SEASONS)].copy()

home_id_col = find_col(games, ["hometeamId", "homeTeamId", "home_team_id"])
away_id_col = find_col(games, ["awayteamId", "awayTeamId", "away_team_id"])
home_score_col = find_col(games, ["homeScore", "hometeamScore", "home_score"])
away_score_col = find_col(games, ["awayScore", "awayteamScore", "away_score"])
completed = (
    games.dropna(subset=[home_score_col, away_score_col])
    .sort_values(["gameDate", game_id_col])
    .reset_index(drop=True)
)

team_id_col = find_col(team_stats, ["teamId", "team_id"])
season_map = completed[[game_id_col, "season"]].drop_duplicates(subset=[game_id_col])
team_stats = team_stats.merge(season_map, left_on=ts_game_id_col, right_on=game_id_col, how="inner")
team_stats = team_stats.sort_values([team_id_col, "season", "gameDate"]).reset_index(drop=True)

pm_col = find_col(team_stats, ["plusMinusPoints"], required=False)
if pm_col is not None:
    team_stats["pm"] = pd.to_numeric(team_stats[pm_col], errors="coerce")
else:
    team_stats["pm"] = (pd.to_numeric(team_stats["teamScore"], errors="coerce")
                        - pd.to_numeric(team_stats["opponentScore"], errors="coerce"))
team_stats["pm"] = team_stats["pm"].fillna(0).astype(float)

team_series = {}
for key, grp in team_stats.groupby([team_id_col, "season"]):
    grp = grp.sort_values("gameDate")
    team_series[key] = (grp["gameDate"].values, grp["pm"].values)


def lags(series, idx):
    hist = series[max(0, idx - SEQ_LEN):idx]
    if len(hist) < SEQ_LEN:
        hist = np.concatenate([np.zeros(SEQ_LEN - len(hist)), hist])
    return hist[::-1]


rows, H_lags, A_lags, margin = [], [], [], []
for _, row in completed.iterrows():
    season, gdate = row["season"], row["gameDate"]
    h_key, a_key = (row[home_id_col], season), (row[away_id_col], season)
    if h_key not in team_series or a_key not in team_series:
        continue
    h_dates, h_pm = team_series[h_key]
    a_dates, a_pm = team_series[a_key]
    h_idx, a_idx = np.searchsorted(h_dates, gdate), np.searchsorted(a_dates, gdate)
    if h_idx < MIN_HISTORY or a_idx < MIN_HISTORY:
        continue
    H_lags.append(lags(h_pm, h_idx))
    A_lags.append(lags(a_pm, a_idx))
    hs, as_ = float(row[home_score_col]), float(row[away_score_col])
    margin.append(hs - as_)
    rows.append((row[game_id_col], gdate, season, row[home_id_col], row[away_id_col], hs, as_))

H_lags, A_lags, margin = np.array(H_lags), np.array(A_lags), np.array(margin)
y_win = (margin > 0).astype(float)
meta = pd.DataFrame(rows, columns=["gameId", "gameDate", "season", "homeTeamId", "awayTeamId", "homeScore", "awayScore"])

split = int(len(margin) * TRAIN_FRAC)
split_date = meta.gameDate.iloc[split]
print(f"\nGames: {len(margin)} | train {split} | test {len(margin) - split} (most recent {1 - TRAIN_FRAC:.0%})")
print(f"Test window: {split_date.date()} -> {meta.gameDate.iloc[-1].date()}")

team_X, team_y, team_dates = [], [], []
for key, (dates, pm) in team_series.items():
    for i in range(MIN_HISTORY, len(pm)):
        if dates[i] >= np.datetime64(split_date):
            break
        team_X.append(lags(pm, i))
        team_y.append(pm[i])
        team_dates.append(dates[i])
order = np.argsort(np.array(team_dates))
team_X, team_y = np.array(team_X)[order], np.array(team_y)[order]

def fit_ar(X_lags, y, p):
    X = np.column_stack([np.ones(len(y)), X_lags[:, :p]])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * XtX_inv))
    return beta, se, np.sqrt(s2)


def forecast(beta, X_lags):
    p = len(beta) - 1
    return beta[0] + X_lags[:, :p] @ beta[1:]


n_val = int(len(team_y) * VAL_FRAC)
val_mse = {}
for p in range(1, SEQ_LEN + 1):
    b, _, _ = fit_ar(team_X[:-n_val], team_y[:-n_val], p)
    val_mse[p] = np.mean((team_y[-n_val:] - forecast(b, team_X[-n_val:])) ** 2)
mean_only_mse = np.mean((team_y[-n_val:] - team_y[:-n_val].mean()) ** 2)
P = min(val_mse, key=val_mse.get)
print(f"\nValidation MSE by lag order p: " + ", ".join(f"{k}:{v:.1f}" for k, v in val_mse.items()))
print(f"(no-memory baseline, predict the average: {mean_only_mse:.1f})  ->  chosen p = {P}")

beta, se, team_sd = fit_ar(team_X, team_y, P)
phi = beta[1:]
roots = np.roots(np.r_[1, -phi])
print(f"AR({P}) lag weights: {np.round(phi, 3)}  |  sum = {phi.sum():.3f}  |  "
      f"stationary: {bool(np.all(np.abs(roots) < 1))}")

f_home = forecast(beta, H_lags)
f_away = forecast(beta, A_lags)
diff = f_home - f_away

hca = np.mean(margin[:split] - diff[:split])
pred_margin = hca + diff
avg_total = np.mean(meta.homeScore.iloc[:split] + meta.awayScore.iloc[:split])
pred_home = (avg_total + pred_margin) / 2
pred_away = (avg_total - pred_margin) / 2
sigma = np.std(margin[:split] - pred_margin[:split], ddof=1)
norm_cdf = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))
p_win = norm_cdf(pred_margin / sigma)

print(f"Home-court edge: {hca:+.2f} pts  |  game-margin residual SD: {sigma:.2f} pts")

m_te, y_te, y_tr = margin[split:], y_win[split:], y_win[:split]
lo, hi = pred_margin[split:] - 1.645 * sigma, pred_margin[split:] + 1.645 * sigma
coverage = np.mean((m_te >= lo) & (m_te <= hi))
print(f"90% forecast interval coverage on test games: {coverage:.1%} (target 90%)")

def scores(name, p, margin_pred=None):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return {
        "model": name,
        "accuracy": np.mean((p >= 0.5) == (y_te == 1)),
        "log_loss": -np.mean(y_te * np.log(p) + (1 - y_te) * np.log(1 - p)),
        "brier": np.mean((p - y_te) ** 2),
        "margin_MAE": np.mean(np.abs(margin_pred - m_te)) if margin_pred is not None else np.nan,
    }


results = [
    scores("Baseline: home team always wins", np.full(len(y_te), y_tr.mean())),
    scores(f"Time series AR({P})", p_win[split:], pred_margin[split:]),
]
cnn = None
cnn_path = os.path.join(REPO_ROOT, "CNN", "results", "cnn_test_predictions.csv")
if os.path.exists(cnn_path):
    cnn = pd.read_csv(cnn_path)
    if "gameId" in cnn.columns:
        test_ids = meta["gameId"].iloc[split:].astype(str).reset_index(drop=True)
        cnn["gameId"] = cnn["gameId"].astype(str)
        cnn = pd.DataFrame({"gameId": test_ids}).merge(cnn, on="gameId", how="left")
        missing = int(cnn["home_win_prob"].isna().sum())
        if missing > 0:
            print(f"! {missing} of {len(cnn)} test games have no CNN prediction -- rerun CNN/predict_nba.py; CNN skipped")
            cnn = None
    elif len(cnn) != len(y_te):
        print(f"! CNN file has {len(cnn)} rows, expected {len(y_te)} -- skipped")
        cnn = None
    if cnn is not None:
        results.append(scores("CNN", cnn["home_win_prob"].values,
                              (cnn["pred_home_score"] - cnn["pred_away_score"]).values))
else:
    print("! CNN/results/cnn_test_predictions.csv not found -- run CNN/predict_nba.py first to include the CNN")

res = pd.DataFrame(results)
res.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
print("\n--- Holdout comparison (same test games) ---")
print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

coef = pd.DataFrame({
    "term": ["intercept"] + [f"lag_{k}" for k in range(1, P + 1)],
    "estimate": beta, "std_error": se,
    "ci90_low": beta - 1.645 * se, "ci90_high": beta + 1.645 * se,
})
coef.to_csv(os.path.join(OUT_DIR, "ar_coefficients.csv"), index=False)

preds = meta.iloc[split:].reset_index(drop=True).copy()
preds["actual_margin"], preds["pred_margin"] = m_te, pred_margin[split:]
preds["pred_home_score"] = np.round(pred_home[split:], 1)
preds["pred_away_score"] = np.round(pred_away[split:], 1)
preds["margin_ci05"], preds["margin_ci95"] = lo, hi
preds["p_home_win"] = p_win[split:]
preds.to_csv(os.path.join(OUT_DIR, "ts_test_predictions.csv"), index=False)

home_mae = np.mean(np.abs(preds["homeScore"] - preds["pred_home_score"]))
away_mae = np.mean(np.abs(preds["awayScore"] - preds["pred_away_score"]))
print(f"Score MAE: Home {home_mae:.2f} pts  |  Away {away_mae:.2f} pts")

team_name_map = dict(zip(team_stats[team_id_col], team_stats["teamName"]))
sample = preds.tail(15).copy()
sample["awayTeam"] = sample["awayTeamId"].map(team_name_map).fillna(sample["awayTeamId"])
sample["homeTeam"] = sample["homeTeamId"].map(team_name_map).fillna(sample["homeTeamId"])
sample["p_home_win"] = (sample["p_home_win"] * 100).round(1).astype(str) + "%"
print("\n--- Sample Predicted Scores (Recent Held-Out Games) ---")
print(sample[["gameDate", "awayTeam", "pred_away_score", "homeTeam", "pred_home_score", "p_home_win"]].to_string(index=False))

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C_TS, C_CNN = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True,
})


def finish(fig, title, subtitle, filename):
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.text(0.02, 0.965, title, ha="left", va="top", fontsize=12, color=INK, weight="bold")
    fig.text(0.02, 0.905, subtitle, ha="left", va="top", fontsize=9, color=INK2)
    fig.savefig(os.path.join(OUT_DIR, filename), dpi=200)
    plt.close(fig)


# Figure 1: AR lag weights -- how much each past game matters
fig, ax = plt.subplots(figsize=(6.5, 4.2))
k = np.arange(1, P + 1)
ax.bar(k, phi, width=0.6, color=C_TS)
ax.errorbar(k, phi, yerr=1.645 * se[1:], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
ax.axhline(0, color=INK2, lw=1)
ax.set_xticks(k)
ax.set_xlabel("Games ago (1 = most recent game)")
ax.set_ylabel("Weight on that game's point differential")
ax.grid(axis="y", color=GRID, lw=0.8)
finish(fig, "How much each past game predicts the next one",
       f"AR({P}) lag weights. Bars = estimate, whiskers = 90% confidence interval.",
       "fig1_ar_lag_weights.png")


# Figure 2: calibration curve on the test set
def calib(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    xs, ys = [], []
    for b in range(bins):
        mask = idx == b
        if mask.sum() >= 15:
            xs.append(p[mask].mean())
            ys.append(y[mask].mean())
    return np.array(xs), np.array(ys)


fig, ax = plt.subplots(figsize=(5.6, 5.8))
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
series = [(f"Time series AR({P})", p_win[split:], C_TS, "o")]
if cnn is not None:
    series.append(("CNN", cnn["home_win_prob"].values, C_CNN, "^"))
for label, p, color, marker in series:
    xs, ys = calib(p, y_te)
    ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=8, mec=SURF, mew=1.5, label=label)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.set_xlabel("Predicted probability the home team wins")
ax.set_ylabel("Share of those games the home team actually won")
ax.grid(color=GRID, lw=0.8)
ax.legend(frameon=False, loc="upper left")
finish(fig, "Do the predicted probabilities hold up?",
       "Held-out games grouped into 10 bins by predicted probability.\nPoints on the dashed line = well calibrated.",
       "fig2_calibration.png")

# Diagnostic: autocorrelation of team +/- (pooled within teams), computed by hand
max_lag = 15
acf, n_obs = [], 0
league_mean = np.mean(team_y)
for lag in range(1, max_lag + 1):
    num, den = 0.0, 0.0
    for _, (dates, pm) in team_series.items():
        x = pm[dates < np.datetime64(split_date)]
        x = x - league_mean
        if len(x) > lag:
            num += x[lag:] @ x[:-lag]
            den += x @ x
            if lag == 1:
                n_obs += len(x)
    acf.append(num / den)
band = 1.96 / np.sqrt(n_obs)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.axhspan(-band, band, color=GRID)
ax.bar(range(1, max_lag + 1), acf, width=0.6, color=C_TS)
ax.axhline(0, color=INK2, lw=1)
ax.set_xticks(range(1, max_lag + 1))
ax.set_xlabel("Games apart (lag)")
ax.set_ylabel("Autocorrelation")
finish(fig, "Autocorrelation of team point differential",
       "Training period, all teams. Gray band = 95% range expected if games were unrelated.", "diag_acf.png")

print(f"\nSaved results and figures to {OUT_DIR}")