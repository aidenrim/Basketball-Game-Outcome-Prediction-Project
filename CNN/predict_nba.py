import glob
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, mean_absolute_error, mean_squared_error

torch.manual_seed(42)
np.random.seed(42)

dataset_path = os.path.abspath("archive")
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Archive directory not found at: {dataset_path}")
print(f"Loading NBA dataset from local archive: {dataset_path}")

def load_csv(filename_pattern):
    matches = glob.glob(os.path.join(dataset_path, filename_pattern))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename_pattern} in {dataset_path}")
    matches.sort()
    print(f"Loaded: {os.path.basename(matches[-1])}")
    return pd.read_csv(matches[-1], low_memory=False)

try:
    team_stats = load_csv("TeamStatisticsExtended.csv")
except FileNotFoundError:
    team_stats = load_csv("TeamStatistics.csv")

games = load_csv("Games.csv")
schedule = load_csv("LeagueSchedule*.csv")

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

team_stats = normalize_date_col(team_stats)
games = normalize_date_col(games)
schedule = normalize_date_col(schedule)

CUTOFF_DATE = "2015-10-01"
team_stats = team_stats[team_stats["gameDate"] >= CUTOFF_DATE].copy()
games = games[games["gameDate"] >= CUTOFF_DATE].copy()

team_id_col = find_col(team_stats, ["teamId", "team_id"])
team_stats = team_stats.sort_values([team_id_col, "gameDate"]).reset_index(drop=True)
games = games.sort_values("gameDate").reset_index(drop=True)

team_names_df = team_stats[[team_id_col, "teamCity", "teamName"]].drop_duplicates(subset=[team_id_col]).copy()
team_names_df["teamFullName"] = team_names_df["teamCity"].astype(str) + " " + team_names_df["teamName"].astype(str)
team_id_to_name = dict(zip(team_names_df[team_id_col], team_names_df["teamFullName"]))

candidate_metrics = [
    "teamScore", "pts", "plusMinusPoints", "reboundsTotal", "assists", "turnovers",
    "steals", "blocks", "fieldGoalsPercentage", "threePointersPercentage",
    "freeThrowsPercentage", "trueShootingPercentage", "offensiveRating",
    "defensiveRating", "netRating", "pace"
]
metrics = [c for c in candidate_metrics if c in team_stats.columns]

if not metrics:
    raise ValueError(f"No matching metric columns found. Available: {list(team_stats.columns)}")

for col in metrics:
    team_stats[col] = pd.to_numeric(team_stats[col], errors="coerce").fillna(0)

team_game_records = {}
for tid, grp in team_stats.groupby(team_id_col):
    grp = grp.sort_values("gameDate").reset_index(drop=True)
    dates = grp["gameDate"].values
    vals = grp[metrics].values.astype(np.float32)
    team_game_records[tid] = (dates, vals)

home_id_col = find_col(games, ["hometeamId", "homeTeamId", "home_team_id"])
away_id_col = find_col(games, ["awayteamId", "awayTeamId", "away_team_id"])
home_score_col = find_col(games, ["homeScore", "hometeamScore", "home_score"])
away_score_col = find_col(games, ["awayScore", "awayteamScore", "away_score"])

completed_games = games.dropna(subset=[home_score_col, away_score_col]).sort_values("gameDate").reset_index(drop=True)

SEQ_LEN = 10
home_seqs, away_seqs = [], []
y_home, y_away, y_win = [], [], []

for _, row in completed_games.iterrows():
    hid = row[home_id_col]
    aid = row[away_id_col]
    gdate = row["gameDate"]

    if hid not in team_game_records or aid not in team_game_records:
        continue

    h_dates, h_vals = team_game_records[hid]
    a_dates, a_vals = team_game_records[aid]

    h_idx = np.searchsorted(h_dates, gdate)
    a_idx = np.searchsorted(a_dates, gdate)

    if h_idx < 3 or a_idx < 3:
        continue

    h_seq = h_vals[max(0, h_idx - SEQ_LEN):h_idx]
    a_seq = a_vals[max(0, a_idx - SEQ_LEN):a_idx]

    if len(h_seq) < SEQ_LEN:
        h_seq = np.vstack([np.tile(h_seq[:1], (SEQ_LEN - len(h_seq), 1)), h_seq])
    if len(a_seq) < SEQ_LEN:
        a_seq = np.vstack([np.tile(a_seq[:1], (SEQ_LEN - len(a_seq), 1)), a_seq])

    hs = float(row[home_score_col])
    as_ = float(row[away_score_col])

    home_seqs.append(h_seq)
    away_seqs.append(a_seq)
    y_home.append(hs)
    y_away.append(as_)
    y_win.append(1.0 if hs > as_ else 0.0)

X_home_arr = np.array(home_seqs, dtype=np.float32)
X_away_arr = np.array(away_seqs, dtype=np.float32)
y_home_arr = np.array(y_home, dtype=np.float32)
y_away_arr = np.array(y_away, dtype=np.float32)
y_win_arr = np.array(y_win, dtype=np.float32)

split_idx = int(len(X_home_arr) * 0.85)

train_vals = np.vstack([
    X_home_arr[:split_idx].reshape(-1, len(metrics)),
    X_away_arr[:split_idx].reshape(-1, len(metrics))
])
scaler = StandardScaler()
scaler.fit(train_vals)

X_home_scaled = scaler.transform(X_home_arr.reshape(-1, len(metrics))).reshape(X_home_arr.shape)
X_away_scaled = scaler.transform(X_away_arr.reshape(-1, len(metrics))).reshape(X_away_arr.shape)

X_h_tensor = torch.tensor(X_home_scaled.transpose(0, 2, 1), dtype=torch.float32)
X_a_tensor = torch.tensor(X_away_scaled.transpose(0, 2, 1), dtype=torch.float32)
y_h_tensor = torch.tensor(y_home_arr, dtype=torch.float32).unsqueeze(1)
y_a_tensor = torch.tensor(y_away_arr, dtype=torch.float32).unsqueeze(1)
y_w_tensor = torch.tensor(y_win_arr, dtype=torch.float32).unsqueeze(1)

X_h_train, X_h_test = X_h_tensor[:split_idx], X_h_tensor[split_idx:]
X_a_train, X_a_test = X_a_tensor[:split_idx], X_a_tensor[split_idx:]
y_h_train, y_h_test = y_h_tensor[:split_idx], y_h_tensor[split_idx:]
y_a_train, y_a_test = y_a_tensor[:split_idx], y_a_tensor[split_idx:]
y_w_train, y_w_test = y_w_tensor[:split_idx], y_w_tensor[split_idx:]

class NBAGameCNN(nn.Module):
    def __init__(self, in_features, embed_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=in_features, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.home_score_head = nn.Linear(64, 1)
        self.away_score_head = nn.Linear(64, 1)
        self.win_head = nn.Linear(64, 1)

    def forward(self, x_home, x_away):
        h_emb = self.conv(x_home)
        a_emb = self.conv(x_away)
        diff = h_emb - a_emb
        fusion = torch.cat([h_emb, a_emb, diff], dim=1)
        hidden = self.fc(fusion)

        pred_home_score = self.home_score_head(hidden)
        pred_away_score = self.away_score_head(hidden)
        win_logits = self.win_head(hidden)
        return pred_home_score, pred_away_score, win_logits

def train_model(model, x_h, x_a, y_h, y_a, y_w, epochs=12, batch_size=64, lr=1e-3):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion_score = nn.HuberLoss()
    criterion_win = nn.BCEWithLogitsLoss()
    n_samples = len(x_h)
    n_batches = int(np.ceil(n_samples / batch_size))

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_samples)
        for b in range(n_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            bh_h = x_h[idx]
            bh_a = x_a[idx]
            by_h = y_h[idx]
            by_a = y_a[idx]
            by_w = y_w[idx]

            optimizer.zero_grad()
            p_h, p_a, p_w = model(bh_h, bh_a)
            loss = criterion_score(p_h, by_h) + criterion_score(p_a, by_a) + 0.1 * criterion_win(p_w, by_w)
            loss.backward()
            optimizer.step()

cnn_model = NBAGameCNN(in_features=len(metrics), embed_dim=64)
train_model(cnn_model, X_h_train, X_a_train, y_h_train, y_a_train, y_w_train, epochs=12, batch_size=64)

cnn_model.eval()
with torch.no_grad():
    test_p_h, test_p_a, test_p_w = cnn_model(X_h_test, X_a_test)
    test_probs = torch.sigmoid(test_p_w).numpy().flatten()
    pred_h_scores = test_p_h.numpy().flatten()
    pred_a_scores = test_p_a.numpy().flatten()
    actual_wins = y_w_test.numpy().flatten()
    actual_h_scores = y_h_test.numpy().flatten()
    actual_a_scores = y_a_test.numpy().flatten()

print("\n--- Holdout Validation (Most Recent 15% of Games) ---")
print(f"Games evaluated     : {len(actual_wins)}")
print(f"Win Accuracy        : {accuracy_score(actual_wins, test_probs >= 0.5):.3f}")
print(f"Log Loss            : {log_loss(actual_wins, test_probs):.4f}")
print(f"Brier Score         : {brier_score_loss(actual_wins, test_probs):.4f}")
print(f"Home Score MAE      : {mean_absolute_error(actual_h_scores, pred_h_scores):.2f} pts (RMSE: {np.sqrt(mean_squared_error(actual_h_scores, pred_h_scores)):.2f})")
print(f"Away Score MAE      : {mean_absolute_error(actual_a_scores, pred_a_scores):.2f} pts (RMSE: {np.sqrt(mean_squared_error(actual_a_scores, pred_a_scores)):.2f})")

results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(results_dir, exist_ok=True)
pd.DataFrame({
    "home_win_prob": test_probs,
    "pred_home_score": pred_h_scores,
    "pred_away_score": pred_a_scores,
}).to_csv(os.path.join(results_dir, "cnn_test_predictions.csv"), index=False)
print(f"Saved CNN holdout predictions to {results_dir}")

train_model(cnn_model, X_h_tensor, X_a_tensor, y_h_tensor, y_a_tensor, y_w_tensor, epochs=8, batch_size=64)

last_recorded_date = completed_games["gameDate"].max()
upcoming = schedule[schedule["gameDate"] > last_recorded_date].copy()
upcoming = upcoming.sort_values("gameDate").head(20)

s_home_col = find_col(upcoming, ["hometeamId", "homeTeamId", "home_team_id"])
s_away_col = find_col(upcoming, ["awayteamId", "awayTeamId", "away_team_id"])

if len(upcoming) > 0:
    upcoming_h_seqs, upcoming_a_seqs = [], []
    valid_upcoming_indices = []

    for idx, row in upcoming.iterrows():
        hid = row[s_home_col]
        aid = row[s_away_col]
        gdate = row["gameDate"]

        if hid in team_game_records:
            h_dates, h_vals = team_game_records[hid]
            h_idx = np.searchsorted(h_dates, gdate)
            h_seq = h_vals[max(0, h_idx - SEQ_LEN):h_idx]
            if len(h_seq) < SEQ_LEN and len(h_seq) > 0:
                h_seq = np.vstack([np.tile(h_seq[:1], (SEQ_LEN - len(h_seq), 1)), h_seq])
            elif len(h_seq) == 0:
                h_seq = np.zeros((SEQ_LEN, len(metrics)), dtype=np.float32)
        else:
            h_seq = np.zeros((SEQ_LEN, len(metrics)), dtype=np.float32)

        if aid in team_game_records:
            a_dates, a_vals = team_game_records[aid]
            a_idx = np.searchsorted(a_dates, gdate)
            a_seq = a_vals[max(0, a_idx - SEQ_LEN):a_idx]
            if len(a_seq) < SEQ_LEN and len(a_seq) > 0:
                a_seq = np.vstack([np.tile(a_seq[:1], (SEQ_LEN - len(a_seq), 1)), a_seq])
            elif len(a_seq) == 0:
                a_seq = np.zeros((SEQ_LEN, len(metrics)), dtype=np.float32)
        else:
            a_seq = np.zeros((SEQ_LEN, len(metrics)), dtype=np.float32)

        upcoming_h_seqs.append(h_seq)
        upcoming_a_seqs.append(a_seq)
        valid_upcoming_indices.append(idx)

    pred_df = upcoming.loc[valid_upcoming_indices].copy()

    up_h_scaled = scaler.transform(np.array(upcoming_h_seqs).reshape(-1, len(metrics))).reshape(-1, SEQ_LEN, len(metrics))
    up_a_scaled = scaler.transform(np.array(upcoming_a_seqs).reshape(-1, len(metrics))).reshape(-1, SEQ_LEN, len(metrics))

    up_h_tensor = torch.tensor(up_h_scaled.transpose(0, 2, 1), dtype=torch.float32)
    up_a_tensor = torch.tensor(up_a_scaled.transpose(0, 2, 1), dtype=torch.float32)

    cnn_model.eval()
    with torch.no_grad():
        up_p_h, up_p_a, up_p_w = cnn_model(up_h_tensor, up_a_tensor)
        pred_df["pred_home_score"] = np.round(up_p_h.numpy().flatten().astype(float), 1)
        pred_df["pred_away_score"] = np.round(up_p_a.numpy().flatten().astype(float), 1)
        win_probs = torch.sigmoid(up_p_w).numpy().flatten()
        pred_df["home_win_prob"] = win_probs
        pred_df["home_win_pct"] = np.round(win_probs * 100, 1).astype(str) + "%"

    home_name_col = find_col(pred_df, ["hometeamName", "homeTeamName", "hometeam", "homeTeam"], required=False)
    away_name_col = find_col(pred_df, ["awayteamName", "awayTeamName", "awayteam", "awayTeam"], required=False)

    if home_name_col and home_name_col in pred_df.columns:
        pred_df["homeTeam"] = pred_df[home_name_col].fillna(pred_df[s_home_col].map(team_id_to_name))
    else:
        pred_df["homeTeam"] = pred_df[s_home_col].map(team_id_to_name)

    if away_name_col and away_name_col in pred_df.columns:
        pred_df["awayTeam"] = pred_df[away_name_col].fillna(pred_df[s_away_col].map(team_id_to_name))
    else:
        pred_df["awayTeam"] = pred_df[s_away_col].map(team_id_to_name)

    pred_df["homeTeam"] = pred_df["homeTeam"].fillna(pred_df[s_home_col].astype(str))
    pred_df["awayTeam"] = pred_df["awayTeam"].fillna(pred_df[s_away_col].astype(str))

    display_cols = ["gameDate", "awayTeam", "pred_away_score", "homeTeam", "pred_home_score", "home_win_pct"]
    display_df = pred_df[display_cols].copy()
    if pd.api.types.is_datetime64_any_dtype(display_df["gameDate"]):
        display_df["gameDate"] = display_df["gameDate"].dt.strftime("%Y-%m-%d %H:%M")
    display_df["pred_away_score"] = display_df["pred_away_score"].map("{:.1f}".format)
    display_df["pred_home_score"] = display_df["pred_home_score"].map("{:.1f}".format)

    print("\n--- Upcoming Game Predictions (CNN Model) ---")
    print(display_df.to_string(index=False))
else:
    print("\nNo upcoming games found after", last_recorded_date.date())
