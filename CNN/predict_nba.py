import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

CUTOFF_DATE = "2015-10-01"
EXCLUDE_COVID_SEASONS = True
SEQ_LEN = 10
MIN_HISTORY = 3
TRAIN_FRAC = 0.85
VAL_FRAC = 0.15
EPOCHS = 15
WIN_LOSS_WEIGHT_CANDIDATES = [1.0, 2.0, 5.0, 10.0, 20.0]

VALID_GAME_TYPES = {
    "Regular Season",
    "Playoffs",
    "Play-in Tournament",
    "NBA Emirates Cup",
    "Emirates NBA Cup",
    "NBA Cup",
}
COVID_SEASONS = {"2019-20", "2020-21"}


def set_seed(seed=42):
    """Set deterministic seeds for NumPy and PyTorch."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def resolve_dataset_path():
    """Locate the local Kaggle NBA archive directory."""
    candidates = [os.path.abspath("archive"), os.path.join(REPO_ROOT, "archive"), os.path.join(SCRIPT_DIR, "archive")]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Archive directory not found. Checked: {candidates}")


def load_csv(dataset_path, filename_pattern):
    """Load the lexicographically latest CSV matching filename_pattern."""
    matches = sorted(glob.glob(os.path.join(dataset_path, filename_pattern)))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename_pattern} in {dataset_path}")
    print(f"Loaded: {os.path.basename(matches[-1])}")
    return pd.read_csv(matches[-1], low_memory=False)


def find_col(df, candidates, required=True):
    """Return the first matching column name (case-insensitive)."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")
    return None


def normalize_date_col(df):
    """Parse game timestamp column into naive UTC-converted datetime 'gameDate'."""
    date_col = find_col(df, ["gameDateTimeEst", "gameDateEst", "gameDate", "date"])
    df["gameDate"] = pd.to_datetime(df[date_col], utc=True, format="mixed").dt.tz_localize(None)
    return df


def extract_season_from_game_id(game_ids):
    """Map NBA gameId (e.g. 22500702) to official season label (e.g. '2025-26')."""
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


def build_padded_sequence(records, key, gdate, seq_len, n_features, min_history=0):
    """Return left-zero-padded (seq_len, n_features) sequence and valid length prior to gdate."""
    if key not in records:
        if min_history > 0:
            return None, 0
        return np.zeros((seq_len, n_features), dtype=np.float32), 0

    dates, vals = records[key]
    idx = int(np.searchsorted(dates, gdate))
    if idx < min_history:
        return None, 0

    seq = vals[max(0, idx - seq_len):idx]
    actual_len = len(seq)
    if actual_len < seq_len:
        pad = np.zeros((seq_len - actual_len, n_features), dtype=np.float32)
        seq = np.vstack([pad, seq]) if actual_len > 0 else pad
    return seq.astype(np.float32), actual_len


def fit_and_scale_sequences(home_arr, away_arr, home_lens, away_lens, fit_count=None, scaler=None):
    """Fit StandardScaler on real (unpadded) rows, scale arrays, and zero-pad missing slots."""
    seq_len = home_arr.shape[1]
    n_features = home_arr.shape[2]

    if scaler is None:
        limit = len(home_arr) if fit_count is None else fit_count
        real_chunks = []
        for i in range(limit):
            hl = home_lens[i]
            al = away_lens[i]
            if hl > 0:
                real_chunks.append(home_arr[i, seq_len - hl:])
            if al > 0:
                real_chunks.append(away_arr[i, seq_len - al:])
        scaler = StandardScaler()
        scaler.fit(np.vstack(real_chunks))

    def _transform(arr, lens):
        scaled = scaler.transform(arr.reshape(-1, n_features)).reshape(arr.shape).astype(np.float32)
        for i, valid_len in enumerate(lens):
            if valid_len < seq_len:
                scaled[i, : seq_len - valid_len, :] = 0.0
        return torch.tensor(scaled.transpose(0, 2, 1), dtype=torch.float32)

    return _transform(home_arr, home_lens), _transform(away_arr, away_lens), scaler


class NBAGameCNN(nn.Module):
    """1D CNN encoder over recent team box-score sequences with score and win heads."""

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
            nn.Flatten(),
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


def train_model(model, x_h, x_a, y_h, y_a, y_w, win_weight, epochs=EPOCHS, batch_size=64, lr=1e-3):
    """Train NBAGameCNN jointly on home/away scores (Huber) and win outcome (weighted BCE)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion_score = nn.HuberLoss()
    criterion_win = nn.BCEWithLogitsLoss()
    n_samples = len(x_h)
    n_batches = int(np.ceil(n_samples / batch_size))

    for _ in range(epochs):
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
            loss = criterion_score(p_h, by_h) + criterion_score(p_a, by_a) + win_weight * criterion_win(p_w, by_w)
            loss.backward()
            optimizer.step()
        scheduler.step()


def evaluate_predictions(model, x_h, x_a, y_h, y_a, y_w):
    """Run inference and return probabilities, scores, and summary calibration/error metrics."""
    model.eval()
    with torch.no_grad():
        p_h, p_a, p_w = model(x_h, x_a)
        probs = np.clip(torch.sigmoid(p_w).numpy().flatten(), 1e-7, 1 - 1e-7)
        pred_h = p_h.numpy().flatten()
        pred_a = p_a.numpy().flatten()
    actual_w = y_w.numpy().flatten()
    actual_h = y_h.numpy().flatten()
    actual_a = y_a.numpy().flatten()
    metrics = {
        "accuracy": accuracy_score(actual_w, probs >= 0.5),
        "log_loss": log_loss(actual_w, probs),
        "brier": brier_score_loss(actual_w, probs),
        "home_mae": mean_absolute_error(actual_h, pred_h),
        "away_mae": mean_absolute_error(actual_a, pred_a),
    }
    return probs, pred_h, pred_a, actual_w, actual_h, actual_a, metrics


def tune_win_loss_weight(
    X_home_train,
    X_away_train,
    h_lens_train,
    a_lens_train,
    y_h_train,
    y_a_train,
    y_w_train,
    n_features,
    candidates,
):
    """Select the outcome-loss weight minimizing log loss on an internal chronological validation split."""
    tune_split = int(len(X_home_train) * (1.0 - VAL_FRAC))
    X_h_sub, X_a_sub, _ = fit_and_scale_sequences(
        X_home_train, X_away_train, h_lens_train, a_lens_train, fit_count=tune_split
    )
    X_h_tr, X_h_val = X_h_sub[:tune_split], X_h_sub[tune_split:]
    X_a_tr, X_a_val = X_a_sub[:tune_split], X_a_sub[tune_split:]
    y_h_tr, y_h_val = y_h_train[:tune_split], y_h_train[tune_split:]
    y_a_tr, y_a_val = y_a_train[:tune_split], y_a_train[tune_split:]
    y_w_tr, y_w_val = y_w_train[:tune_split], y_w_train[tune_split:]

    print("\n--- Tuning CNN Outcome Loss Weight (Internal Validation Split) ---")
    results = {}
    for w in [0.1] + list(candidates):
        set_seed(42)
        model = NBAGameCNN(in_features=n_features, embed_dim=64)
        train_model(model, X_h_tr, X_a_tr, y_h_tr, y_a_tr, y_w_tr, win_weight=w, epochs=EPOCHS, batch_size=64)
        _, _, _, _, _, _, m = evaluate_predictions(model, X_h_val, X_a_val, y_h_val, y_a_val, y_w_val)
        tag = " (baseline ref)" if w == 0.1 else ""
        print(
            f"  weight={w:4.1f}{tag:15s} | val_log_loss={m['log_loss']:.4f} | "
            f"val_brier={m['brier']:.4f} | val_acc={m['accuracy']:.3f} | "
            f"score_MAE=({m['home_mae']:.2f}, {m['away_mae']:.2f})"
        )
        if w in candidates:
            results[w] = m["log_loss"]

    best_weight = min(results, key=results.get)
    print(f"Chosen CNN outcome loss weight: {best_weight} (lowest val_log_loss={results[best_weight]:.4f})")
    return best_weight


def main():
    set_seed(42)
    dataset_path = resolve_dataset_path()
    print(f"Loading NBA dataset from local archive: {dataset_path}")

    try:
        team_stats = load_csv(dataset_path, "TeamStatisticsExtended.csv")
    except FileNotFoundError:
        team_stats = load_csv(dataset_path, "TeamStatistics.csv")

    games = load_csv(dataset_path, "Games.csv")
    schedule = load_csv(dataset_path, "LeagueSchedule*.csv")

    team_stats = normalize_date_col(team_stats)
    games = normalize_date_col(games)
    schedule = normalize_date_col(schedule)

    games = games[games["gameDate"] >= CUTOFF_DATE].copy()
    game_type_col = find_col(games, ["gameType", "game_type"])
    games = games[games[game_type_col].isin(VALID_GAME_TYPES)].copy()

    game_id_col = find_col(games, ["gameId", "game_id"])
    ts_game_id_col = find_col(team_stats, ["gameId", "game_id"])
    games["season"] = extract_season_from_game_id(games[game_id_col])
    if EXCLUDE_COVID_SEASONS:
        games = games[~games["season"].isin(COVID_SEASONS)].copy()

    home_id_col = find_col(games, ["hometeamId", "homeTeamId", "home_team_id"])
    away_id_col = find_col(games, ["awayteamId", "awayTeamId", "away_team_id"])
    home_score_col = find_col(games, ["homeScore", "hometeamScore", "home_score"])
    away_score_col = find_col(games, ["awayScore", "awayteamScore", "away_score"])
    completed_games = (
        games.dropna(subset=[home_score_col, away_score_col])
        .sort_values(["gameDate", game_id_col])
        .reset_index(drop=True)
    )

    # Filter team_stats via Games.csv gameId so rows with missing gameType in TeamStatisticsExtended are handled
    team_id_col = find_col(team_stats, ["teamId", "team_id"])
    valid_season_map = completed_games[[game_id_col, "season"]].drop_duplicates(subset=[game_id_col])
    team_stats = team_stats.merge(valid_season_map, left_on=ts_game_id_col, right_on=game_id_col, how="inner")
    team_stats = team_stats.sort_values([team_id_col, "season", "gameDate"]).reset_index(drop=True)

    team_names_df = team_stats[[team_id_col, "teamCity", "teamName"]].drop_duplicates(subset=[team_id_col]).copy()
    team_names_df["teamFullName"] = team_names_df["teamCity"].astype(str) + " " + team_names_df["teamName"].astype(str)
    team_id_to_name = dict(zip(team_names_df[team_id_col], team_names_df["teamFullName"]))

    candidate_metrics = [
        "teamScore", "pts", "plusMinusPoints", "reboundsTotal", "assists", "turnovers",
        "steals", "blocks", "fieldGoalsPercentage", "threePointersPercentage",
        "freeThrowsPercentage", "trueShootingPercentage", "offensiveRating",
        "defensiveRating", "netRating", "pace",
    ]
    metrics = [c for c in candidate_metrics if c in team_stats.columns]
    if not metrics:
        raise ValueError(f"No matching metric columns found. Available: {list(team_stats.columns)}")

    for col in metrics:
        team_stats[col] = pd.to_numeric(team_stats[col], errors="coerce").fillna(0)

    # Reset team box-score histories at the start of every season
    team_game_records = {}
    for (tid, season), grp in team_stats.groupby([team_id_col, "season"]):
        grp = grp.sort_values("gameDate").reset_index(drop=True)
        team_game_records[(tid, season)] = (
            grp["gameDate"].values,
            grp[metrics].values.astype(np.float32),
        )

    home_seqs, away_seqs = [], []
    home_lens, away_lens = [], []
    y_home, y_away, y_win = [], [], []
    kept_game_ids = []

    for _, row in completed_games.iterrows():
        hid = row[home_id_col]
        aid = row[away_id_col]
        season = row["season"]
        gdate = row["gameDate"]

        h_seq, h_len = build_padded_sequence(
            team_game_records, (hid, season), gdate, SEQ_LEN, len(metrics), min_history=MIN_HISTORY
        )
        a_seq, a_len = build_padded_sequence(
            team_game_records, (aid, season), gdate, SEQ_LEN, len(metrics), min_history=MIN_HISTORY
        )
        if h_seq is None or a_seq is None:
            continue

        hs = float(row[home_score_col])
        as_ = float(row[away_score_col])

        home_seqs.append(h_seq)
        away_seqs.append(a_seq)
        home_lens.append(h_len)
        away_lens.append(a_len)
        y_home.append(hs)
        y_away.append(as_)
        y_win.append(1.0 if hs > as_ else 0.0)
        kept_game_ids.append(row[game_id_col])

    X_home_arr = np.array(home_seqs, dtype=np.float32)
    X_away_arr = np.array(away_seqs, dtype=np.float32)
    y_h_tensor = torch.tensor(y_home, dtype=torch.float32).unsqueeze(1)
    y_a_tensor = torch.tensor(y_away, dtype=torch.float32).unsqueeze(1)
    y_w_tensor = torch.tensor(y_win, dtype=torch.float32).unsqueeze(1)

    split_idx = int(len(X_home_arr) * TRAIN_FRAC)

    best_win_weight = tune_win_loss_weight(
        X_home_arr[:split_idx],
        X_away_arr[:split_idx],
        home_lens[:split_idx],
        away_lens[:split_idx],
        y_h_tensor[:split_idx],
        y_a_tensor[:split_idx],
        y_w_tensor[:split_idx],
        n_features=len(metrics),
        candidates=WIN_LOSS_WEIGHT_CANDIDATES,
    )

    X_h_tensor, X_a_tensor, scaler = fit_and_scale_sequences(
        X_home_arr, X_away_arr, home_lens, away_lens, fit_count=split_idx
    )

    X_h_train, X_h_test = X_h_tensor[:split_idx], X_h_tensor[split_idx:]
    X_a_train, X_a_test = X_a_tensor[:split_idx], X_a_tensor[split_idx:]
    y_h_train, y_h_test = y_h_tensor[:split_idx], y_h_tensor[split_idx:]
    y_a_train, y_a_test = y_a_tensor[:split_idx], y_a_tensor[split_idx:]
    y_w_train, y_w_test = y_w_tensor[:split_idx], y_w_tensor[split_idx:]

    set_seed(42)
    cnn_model = NBAGameCNN(in_features=len(metrics), embed_dim=64)
    train_model(
        cnn_model,
        X_h_train,
        X_a_train,
        y_h_train,
        y_a_train,
        y_w_train,
        win_weight=best_win_weight,
        epochs=EPOCHS,
        batch_size=64,
    )

    test_probs, pred_h_scores, pred_a_scores, actual_wins, actual_h_scores, actual_a_scores, test_metrics = (
        evaluate_predictions(cnn_model, X_h_test, X_a_test, y_h_test, y_a_test, y_w_test)
    )

    print(f"\n--- Holdout Validation (Most Recent {1 - TRAIN_FRAC:.0%} of Games, weight={best_win_weight}) ---")
    print(f"Games evaluated     : {len(actual_wins)}")
    print(f"Win Accuracy        : {test_metrics['accuracy']:.3f}")
    print(f"Log Loss            : {test_metrics['log_loss']:.4f}")
    print(f"Brier Score         : {test_metrics['brier']:.4f}")
    print(
        f"Home Score MAE      : {test_metrics['home_mae']:.2f} pts "
        f"(RMSE: {np.sqrt(mean_squared_error(actual_h_scores, pred_h_scores)):.2f})"
    )
    print(
        f"Away Score MAE      : {test_metrics['away_mae']:.2f} pts "
        f"(RMSE: {np.sqrt(mean_squared_error(actual_a_scores, pred_a_scores)):.2f})"
    )

    results_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    pd.DataFrame({
        "gameId": kept_game_ids[split_idx:],
        "home_win_prob": test_probs,
        "pred_home_score": pred_h_scores,
        "pred_away_score": pred_a_scores,
    }).to_csv(os.path.join(results_dir, "cnn_test_predictions.csv"), index=False)
    print(f"Saved CNN holdout predictions to {results_dir}")

    # Fine-tune on all completed games before predicting upcoming schedule
    train_model(
        cnn_model,
        X_h_tensor,
        X_a_tensor,
        y_h_tensor,
        y_a_tensor,
        y_w_tensor,
        win_weight=best_win_weight,
        epochs=8,
        batch_size=64,
    )

    last_recorded_date = completed_games["gameDate"].max()
    upcoming = schedule[schedule["gameDate"] > last_recorded_date].copy()
    label_col = find_col(upcoming, ["gameLabel", "game_label"], required=False)
    if label_col is not None:
        upcoming = upcoming[
            ~upcoming[label_col].astype(str).str.contains("Preseason|All-Star|Rising Stars", case=False, na=False)
        ].copy()
    upcoming = upcoming.sort_values("gameDate").head(20)

    if len(upcoming) > 0:
        s_home_col = find_col(upcoming, ["hometeamId", "homeTeamId", "home_team_id"])
        s_away_col = find_col(upcoming, ["awayteamId", "awayTeamId", "away_team_id"])
        s_gid_col = find_col(upcoming, ["gameId", "game_id"])
        upcoming["season"] = extract_season_from_game_id(upcoming[s_gid_col])

        upcoming_h_seqs, upcoming_a_seqs = [], []
        upcoming_h_lens, upcoming_a_lens = [], []
        valid_upcoming_indices = []

        for idx, row in upcoming.iterrows():
            hid = row[s_home_col]
            aid = row[s_away_col]
            season = row["season"]
            gdate = row["gameDate"]

            h_seq, h_len = build_padded_sequence(
                team_game_records, (hid, season), gdate, SEQ_LEN, len(metrics), min_history=0
            )
            a_seq, a_len = build_padded_sequence(
                team_game_records, (aid, season), gdate, SEQ_LEN, len(metrics), min_history=0
            )
            upcoming_h_seqs.append(h_seq)
            upcoming_a_seqs.append(a_seq)
            upcoming_h_lens.append(h_len)
            upcoming_a_lens.append(a_len)
            valid_upcoming_indices.append(idx)

        pred_df = upcoming.loc[valid_upcoming_indices].copy()
        up_h_tensor, up_a_tensor, _ = fit_and_scale_sequences(
            np.array(upcoming_h_seqs, dtype=np.float32),
            np.array(upcoming_a_seqs, dtype=np.float32),
            upcoming_h_lens,
            upcoming_a_lens,
            scaler=scaler,
        )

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


if __name__ == "__main__":
    main()