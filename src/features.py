"""Feature engineering for WTA match prediction.

Computes features strictly from *past* data to avoid data leakage.
Every feature for match i is calculated using only matches 0..i-1.
"""

import pandas as pd
import numpy as np
from collections import defaultdict


# ---------------------------------------------------------------------------
# ELO rating system
# ---------------------------------------------------------------------------

INITIAL_ELO = 1500
K_FACTOR_BASE = 32
K_FACTOR_GS_BONUS = 8   # extra K for Grand Slam matches
K_FACTOR_MIN = 16       # floor once a player has played many matches


def _expected_score(rating_a, rating_b):
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))


def _dynamic_k(matches_played, is_grandslam=False):
    """K-factor that decays with experience; boosted for Grand Slams."""
    # Starts high for new players, decays toward K_FACTOR_MIN
    k = max(K_FACTOR_MIN, K_FACTOR_BASE * (1.0 + 10.0 / (matches_played + 10)))
    if is_grandslam:
        k += K_FACTOR_GS_BONUS
    return k


def compute_elo(matches):
    """Compute overall and surface-specific ELO ratings.

    Iterates chronologically. For each match the ELO values are recorded
    *before* they are updated, so the feature reflects pre-match strength
    (no leakage).

    Dynamic K-factor: decays with number of matches played; boosted for GSs.

    Returns the matches DataFrame with added columns:
        winner_elo, loser_elo, elo_diff,
        winner_surface_elo, loser_surface_elo, surface_elo_diff
    """
    elo = defaultdict(lambda: INITIAL_ELO)
    surface_elo = defaultdict(lambda: defaultdict(lambda: INITIAL_ELO))
    matches_played = defaultdict(int)   # total matches played per player

    w_elo, l_elo = [], []
    w_selo, l_selo = [], []

    for _, row in matches.iterrows():
        wid = row["winner_id"]
        lid = row["loser_id"]
        surf = row.get("surface", "Hard")
        if pd.isna(surf):
            surf = "Hard"
        is_gs = (row.get("tourney_level", "") == "G")

        # record pre-match ratings
        w_elo.append(elo[wid])
        l_elo.append(elo[lid])
        w_selo.append(surface_elo[surf][wid])
        l_selo.append(surface_elo[surf][lid])

        # dynamic K per player
        k_w = _dynamic_k(matches_played[wid], is_gs)
        k_l = _dynamic_k(matches_played[lid], is_gs)

        # update overall ELO
        exp_w = _expected_score(elo[wid], elo[lid])
        elo[wid] += k_w * (1 - exp_w)
        elo[lid] += k_l * (0 - (1 - exp_w))

        # update surface-specific ELO
        exp_w_s = _expected_score(surface_elo[surf][wid], surface_elo[surf][lid])
        surface_elo[surf][wid] += k_w * (1 - exp_w_s)
        surface_elo[surf][lid] += k_l * (0 - (1 - exp_w_s))

        # increment match counts
        matches_played[wid] += 1
        matches_played[lid] += 1

    matches = matches.copy()
    matches["winner_elo"] = w_elo
    matches["loser_elo"] = l_elo
    matches["elo_diff"] = matches["winner_elo"] - matches["loser_elo"]
    matches["winner_surface_elo"] = w_selo
    matches["loser_surface_elo"] = l_selo
    matches["surface_elo_diff"] = matches["winner_surface_elo"] - matches["loser_surface_elo"]
    return matches


# ---------------------------------------------------------------------------
# Rolling win percentages
# ---------------------------------------------------------------------------

def compute_rolling_win_pct(matches, windows=(10, 25, 50)):
    """Compute rolling win percentage over the last N matches for each player.

    For each match, looks back at each player's last N completed matches
    (prior to this match) and computes their win rate.
    """
    player_history = defaultdict(list)  # player_id -> list of (match_index, won)
    results = {f"p1_win_pct_{w}": [] for w in windows}
    results.update({f"p2_win_pct_{w}": [] for w in windows})

    for idx, row in matches.iterrows():
        wid = row["winner_id"]
        lid = row["loser_id"]

        for w in windows:
            # winner's recent form
            hist_w = player_history[wid]
            if len(hist_w) >= w:
                recent = hist_w[-w:]
            else:
                recent = hist_w
            results[f"p1_win_pct_{w}"].append(
                np.mean([r[1] for r in recent]) if recent else 0.5
            )

            # loser's recent form
            hist_l = player_history[lid]
            if len(hist_l) >= w:
                recent = hist_l[-w:]
            else:
                recent = hist_l
            results[f"p2_win_pct_{w}"].append(
                np.mean([r[1] for r in recent]) if recent else 0.5
            )

        player_history[wid].append((idx, 1))
        player_history[lid].append((idx, 0))

    matches = matches.copy()
    for col, vals in results.items():
        matches[col] = vals
    return matches


# ---------------------------------------------------------------------------
# Head-to-head record
# ---------------------------------------------------------------------------

def compute_head_to_head(matches):
    """Compute head-to-head win count for each player pair before each match."""
    h2h = defaultdict(lambda: defaultdict(int))  # h2h[a][b] = wins for a vs b

    p1_h2h_wins, p2_h2h_wins = [], []

    for _, row in matches.iterrows():
        wid = row["winner_id"]
        lid = row["loser_id"]

        p1_h2h_wins.append(h2h[wid][lid])
        p2_h2h_wins.append(h2h[lid][wid])

        h2h[wid][lid] += 1

    matches = matches.copy()
    matches["p1_h2h_wins"] = p1_h2h_wins
    matches["p2_h2h_wins"] = p2_h2h_wins
    matches["h2h_diff"] = matches["p1_h2h_wins"] - matches["p2_h2h_wins"]
    return matches


# ---------------------------------------------------------------------------
# Serve / return rolling statistics
# ---------------------------------------------------------------------------

SERVE_WINDOW = 20  # rolling window size for serve stats


def _safe_div(num, den, default=np.nan):
    """Divide num by den element-wise; returns default if den is zero."""
    if den == 0 or pd.isna(den) or pd.isna(num):
        return default
    return num / den


def compute_rolling_serve_stats(matches):
    """Compute rolling serve/return stats (last SERVE_WINDOW matches) per player.

    Stats computed from w_/l_ columns present in the Sackmann CSVs.
    All values recorded *before* updating with the current match (no leakage).

    Adds winner_ and loser_ prefixed columns for:
        ace_rate, df_rate, first_serve_pct, first_srv_win_pct,
        second_srv_win_pct, bp_saved_pct
    """
    # Serve stat accumulators: player_id -> deque of dicts (one per past match)
    from collections import deque

    stat_cols = [
        "ace_rate", "df_rate", "first_serve_pct",
        "first_srv_win_pct", "second_srv_win_pct", "bp_saved_pct",
    ]

    # Storage: player_id -> deque of per-match stat dicts
    player_serve_hist = defaultdict(lambda: deque(maxlen=SERVE_WINDOW))

    out = {f"winner_{s}": [] for s in stat_cols}
    out.update({f"loser_{s}": [] for s in stat_cols})

    def _mean_stat(hist, key):
        vals = [d[key] for d in hist if not pd.isna(d[key])]
        return np.mean(vals) if vals else np.nan

    def _extract_stats(ace, df_, svpt, first_in, first_won, second_won, bp_saved, bp_faced):
        """Compute per-match serve stat ratios."""
        return {
            "ace_rate": _safe_div(ace, svpt, np.nan),
            "df_rate": _safe_div(df_, svpt, np.nan),
            "first_serve_pct": _safe_div(first_in, svpt, np.nan),
            "first_srv_win_pct": _safe_div(first_won, first_in, np.nan),
            "second_srv_win_pct": _safe_div(second_won, svpt - first_in if (
                not pd.isna(svpt) and not pd.isna(first_in)) else np.nan, np.nan),
            "bp_saved_pct": _safe_div(bp_saved, bp_faced, np.nan),
        }

    for _, row in matches.iterrows():
        wid = row["winner_id"]
        lid = row["loser_id"]

        # --- record pre-match rolling averages (winner perspective) ---
        w_hist = player_serve_hist[wid]
        for s in stat_cols:
            out[f"winner_{s}"].append(_mean_stat(w_hist, s))

        # --- record pre-match rolling averages (loser perspective) ---
        l_hist = player_serve_hist[lid]
        for s in stat_cols:
            out[f"loser_{s}"].append(_mean_stat(l_hist, s))

        # --- now update histories with this match's stats ---
        w_stats = _extract_stats(
            row.get("w_ace", np.nan),
            row.get("w_df", np.nan),
            row.get("w_svpt", np.nan),
            row.get("w_1stIn", np.nan),
            row.get("w_1stWon", np.nan),
            row.get("w_2ndWon", np.nan),
            row.get("w_bpSaved", np.nan),
            row.get("w_bpFaced", np.nan),
        )
        l_stats = _extract_stats(
            row.get("l_ace", np.nan),
            row.get("l_df", np.nan),
            row.get("l_svpt", np.nan),
            row.get("l_1stIn", np.nan),
            row.get("l_1stWon", np.nan),
            row.get("l_2ndWon", np.nan),
            row.get("l_bpSaved", np.nan),
            row.get("l_bpFaced", np.nan),
        )
        player_serve_hist[wid].append(w_stats)
        player_serve_hist[lid].append(l_stats)

    matches = matches.copy()
    for col, vals in out.items():
        matches[col] = vals

    return matches


# ---------------------------------------------------------------------------
# Momentum features
# ---------------------------------------------------------------------------

def compute_momentum(matches):
    """Compute momentum features for each player before each match.

    Features (winner/loser prefixed):
        days_since_last_match   — rest/fatigue signal
        win_streak              — consecutive wins entering this match
        matches_last_30d        — activity/fatigue over recent calendar window
    """
    last_match_date = {}       # player_id -> date of last match
    win_streak = defaultdict(int)   # player_id -> current consecutive win count
    match_dates = defaultdict(list)  # player_id -> sorted list of past match dates

    w_days_rest, l_days_rest = [], []
    w_streak, l_streak = [], []
    w_last30, l_last30 = [], []

    for _, row in matches.iterrows():
        wid = row["winner_id"]
        lid = row["loser_id"]
        date = row["tourney_date"]

        # days since last match
        w_days = (date - last_match_date[wid]).days if wid in last_match_date else np.nan
        l_days = (date - last_match_date[lid]).days if lid in last_match_date else np.nan
        w_days_rest.append(w_days)
        l_days_rest.append(l_days)

        # current win streak (before this match)
        w_streak.append(win_streak[wid])
        l_streak.append(win_streak[lid])

        # matches played in last 30 days (before this match)
        cutoff = date - pd.Timedelta(days=30)
        w_recent = sum(1 for d in match_dates[wid] if d >= cutoff)
        l_recent = sum(1 for d in match_dates[lid] if d >= cutoff)
        w_last30.append(w_recent)
        l_last30.append(l_recent)

        # --- update state after recording pre-match values ---
        last_match_date[wid] = date
        last_match_date[lid] = date

        win_streak[wid] += 1
        win_streak[lid] = 0

        match_dates[wid].append(date)
        match_dates[lid].append(date)

    matches = matches.copy()
    matches["winner_days_rest"] = w_days_rest
    matches["loser_days_rest"] = l_days_rest
    matches["winner_win_streak"] = w_streak
    matches["loser_win_streak"] = l_streak
    matches["winner_matches_last30"] = w_last30
    matches["loser_matches_last30"] = l_last30

    return matches


# ---------------------------------------------------------------------------
# Assemble all features into a model-ready DataFrame
# ---------------------------------------------------------------------------

SURFACE_MAP = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}

ROUND_MAP = {
    "F": 7, "SF": 6, "QF": 5, "R16": 4, "R32": 3,
    "R64": 2, "R128": 1, "RR": 3, "BR": 0, "ER": 0,
}

TOURNEY_LEVEL_MAP = {"G": 4, "PM": 3, "P": 3, "F": 5, "I": 2, "D": 1}

SERVE_STAT_COLS = [
    "ace_rate", "df_rate", "first_serve_pct",
    "first_srv_win_pct", "second_srv_win_pct", "bp_saved_pct",
]

SERVE_FILL = {
    "ace_rate": 0.04,
    "df_rate": 0.04,
    "first_serve_pct": 0.60,
    "first_srv_win_pct": 0.65,
    "second_srv_win_pct": 0.45,
    "bp_saved_pct": 0.55,
}


def build_feature_matrix(matches):
    """Build a model-ready feature matrix from enriched match data.

    Each row is a match. The target is binary: 1 = player1 wins, 0 = player2 wins.
    To avoid winner/loser bias, we randomly assign which player is p1 vs p2.
    """
    rng = np.random.RandomState(42)
    swap = rng.randint(0, 2, size=len(matches)).astype(bool)

    df = pd.DataFrame()

    # Target: did p1 win?
    df["target"] = (~swap).astype(int)

    # ELO features — swap perspective based on random assignment
    df["elo_diff"] = np.where(swap, -matches["elo_diff"], matches["elo_diff"])
    df["surface_elo_diff"] = np.where(
        swap, -matches["surface_elo_diff"], matches["surface_elo_diff"]
    )
    df["p1_elo"] = np.where(swap, matches["loser_elo"], matches["winner_elo"])
    df["p2_elo"] = np.where(swap, matches["winner_elo"], matches["loser_elo"])
    df["p1_surface_elo"] = np.where(
        swap, matches["loser_surface_elo"], matches["winner_surface_elo"]
    )
    df["p2_surface_elo"] = np.where(
        swap, matches["winner_surface_elo"], matches["loser_surface_elo"]
    )

    # Rolling win percentages
    for w in (10, 25, 50):
        col1 = f"p1_win_pct_{w}"
        col2 = f"p2_win_pct_{w}"
        df[f"win_pct_diff_{w}"] = np.where(
            swap,
            matches[col2] - matches[col1],
            matches[col1] - matches[col2],
        )

    # Head-to-head
    df["h2h_diff"] = np.where(swap, -matches["h2h_diff"], matches["h2h_diff"])

    # Rank difference
    w_rank = matches["winner_rank"].fillna(500).values
    l_rank = matches["loser_rank"].fillna(500).values
    df["rank_diff"] = np.where(swap, w_rank - l_rank, l_rank - w_rank)
    # lower rank = better, so negative rank_diff means p1 is ranked higher

    df["rank_pts_diff"] = np.where(
        swap,
        matches["loser_rank_points"].fillna(0) - matches["winner_rank_points"].fillna(0),
        matches["winner_rank_points"].fillna(0) - matches["loser_rank_points"].fillna(0),
    )

    # Age difference
    w_age = matches["winner_age"].fillna(25).values
    l_age = matches["loser_age"].fillna(25).values
    df["age_diff"] = np.where(swap, l_age - w_age, w_age - l_age)

    # Height difference
    w_ht = matches["winner_ht"].fillna(170).values
    l_ht = matches["loser_ht"].fillna(170).values
    df["height_diff"] = np.where(swap, l_ht - w_ht, w_ht - l_ht)

    # Surface (encoded)
    df["surface"] = matches["surface"].map(SURFACE_MAP).fillna(0).astype(int)

    # Round importance
    df["round"] = matches["round"].map(ROUND_MAP).fillna(0).astype(int)

    # Tournament level
    df["tourney_level"] = (
        matches["tourney_level"].map(TOURNEY_LEVEL_MAP).fillna(1).astype(int)
    )

    # --- Serve / return statistics ---
    for stat in SERVE_STAT_COLS:
        w_col = f"winner_{stat}"
        l_col = f"loser_{stat}"
        fill_val = SERVE_FILL[stat]
        p1_vals = np.where(
            swap,
            matches[l_col].fillna(fill_val),
            matches[w_col].fillna(fill_val),
        )
        p2_vals = np.where(
            swap,
            matches[w_col].fillna(fill_val),
            matches[l_col].fillna(fill_val),
        )
        df[f"p1_{stat}"] = p1_vals
        df[f"p2_{stat}"] = p2_vals
        df[f"{stat}_diff"] = p1_vals - p2_vals

    # --- Momentum features ---
    w_days = matches["winner_days_rest"].values
    l_days = matches["loser_days_rest"].values
    # Fill NaN (first match ever) with median-ish value of 14 days
    w_days_filled = np.where(np.isnan(w_days.astype(float)), 14.0, w_days.astype(float))
    l_days_filled = np.where(np.isnan(l_days.astype(float)), 14.0, l_days.astype(float))

    df["p1_days_rest"] = np.where(swap, l_days_filled, w_days_filled)
    df["p2_days_rest"] = np.where(swap, w_days_filled, l_days_filled)
    df["days_rest_diff"] = df["p1_days_rest"] - df["p2_days_rest"]

    w_streak = matches["winner_win_streak"].values.astype(float)
    l_streak = matches["loser_win_streak"].values.astype(float)
    df["p1_win_streak"] = np.where(swap, l_streak, w_streak)
    df["p2_win_streak"] = np.where(swap, w_streak, l_streak)
    df["win_streak_diff"] = df["p1_win_streak"] - df["p2_win_streak"]

    w_last30 = matches["winner_matches_last30"].values.astype(float)
    l_last30 = matches["loser_matches_last30"].values.astype(float)
    df["p1_matches_last30"] = np.where(swap, l_last30, w_last30)
    df["p2_matches_last30"] = np.where(swap, w_last30, l_last30)
    df["matches_last30_diff"] = df["p1_matches_last30"] - df["p2_matches_last30"]

    # --- Advanced features (score-based, trajectory, fatigue, venue) ---
    try:
        from advanced_features import ADVANCED_FEATURE_NAMES
        from ibm_features import build_ibm_feature_cols
    except ModuleNotFoundError:
        from src.advanced_features import ADVANCED_FEATURE_NAMES
        from src.ibm_features import build_ibm_feature_cols

    for feat in ADVANCED_FEATURE_NAMES:
        w_col = f"winner_{feat}"
        l_col = f"loser_{feat}"
        if w_col in matches.columns:
            w_vals = matches[w_col].values.astype(float)
            l_vals = matches[l_col].values.astype(float)
            p1 = np.where(swap, l_vals, w_vals)
            p2 = np.where(swap, w_vals, l_vals)
            df[f"{feat}_diff"] = p1 - p2

    # --- IBM-inspired features (pseudo-odds, surface h2h, in-tournament) ---
    if "winner_elo_prob" in matches.columns:
        ibm_cols, _ = build_ibm_feature_cols(matches)
        for col, vals in ibm_cols.items():
            df[col] = vals

    # Keep date for temporal splitting
    df["tourney_date"] = matches["tourney_date"].values

    return df
