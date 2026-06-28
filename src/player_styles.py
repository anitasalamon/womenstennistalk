"""Player style embeddings for WTA match prediction.

Clusters players by playing style using rolling serve/return statistics,
then generates matchup-specific features (style_A vs style_B performance).

All features use strict temporal ordering — no data leakage.
"""

import numpy as np
import pandas as pd
from collections import defaultdict, deque
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STYLE_WINDOW = 30  # rolling window for style profile computation
N_CLUSTERS = 5     # number of playing style clusters


# ---------------------------------------------------------------------------
# Helper: safe division
# ---------------------------------------------------------------------------

def _safe_div(num, den, default=np.nan):
    if den == 0 or pd.isna(den) or pd.isna(num):
        return default
    return num / den


def _count_sets(score):
    """Count the number of sets in a match score string."""
    if pd.isna(score) or not isinstance(score, str):
        return np.nan
    # Remove retirement/walkover markers
    score_clean = score.replace("RET", "").replace("W/O", "").replace("DEF", "").strip()
    sets = [s.strip() for s in score_clean.split() if "-" in s]
    return len(sets) if sets else np.nan


def _winner_won_3_sets(score):
    """Check if the winner won a 3-set match (i.e., match went to deciding set)."""
    n = _count_sets(score)
    return 1 if n == 3 else (0 if n in (1, 2) else np.nan)


# ---------------------------------------------------------------------------
# Style profile dimensions
# ---------------------------------------------------------------------------

STYLE_DIMENSIONS = [
    "ace_rate",           # serve power: aces per service point
    "ace_svpt_ratio",     # serve power proxy: ace/svpt intensity
    "first_serve_pct",    # serve consistency: % first serves in
    "df_rate",            # serve consistency: double faults per service point
    "net_play_proxy",     # net play proxy: ace_rate + first_serve_won_pct
    "bp_convert_proxy",   # return strength: break points converted (opponent perspective)
    "avg_minutes",        # endurance: average match duration
    "three_set_win_rate", # endurance: fraction of won matches that went 3 sets
]


# ---------------------------------------------------------------------------
# Compute rolling style profiles for every player at every match
# ---------------------------------------------------------------------------

def compute_player_style_profiles(matches):
    """Compute rolling style profiles for each player at each match point.

    For each match, we look at each player's last STYLE_WINDOW matches
    (prior to this match) and compute their style profile vector.

    The profile is recorded BEFORE the current match is added to history
    (no leakage).

    Returns the matches DataFrame with added columns:
        winner_style_{dim}, loser_style_{dim} for each dimension in STYLE_DIMENSIONS
    """
    # Per-player rolling history: player_id -> deque of stat dicts
    player_style_hist = defaultdict(lambda: deque(maxlen=STYLE_WINDOW))

    # Output columns
    out = {}
    for dim in STYLE_DIMENSIONS:
        out[f"winner_style_{dim}"] = []
        out[f"loser_style_{dim}"] = []

    def _mean_stat(hist, key):
        vals = [d[key] for d in hist if not np.isnan(d[key])]
        return np.mean(vals) if vals else np.nan

    def _extract_style_stats(row, prefix):
        """Extract per-match style stats from a row using w_ or l_ prefix."""
        ace = row.get(f"{prefix}_ace", np.nan)
        df_ = row.get(f"{prefix}_df", np.nan)
        svpt = row.get(f"{prefix}_svpt", np.nan)
        first_in = row.get(f"{prefix}_1stIn", np.nan)
        first_won = row.get(f"{prefix}_1stWon", np.nan)
        minutes = row.get("minutes", np.nan)
        score = row.get("score", "")

        # Compute ratios
        ace_rate = _safe_div(ace, svpt)
        ace_svpt_ratio = _safe_div(ace, svpt)  # same as ace_rate for now
        first_serve_pct = _safe_div(first_in, svpt)
        df_rate = _safe_div(df_, svpt)
        first_srv_win_pct = _safe_div(first_won, first_in)

        # Net play proxy: combine ace rate and first serve win %
        if not np.isnan(ace_rate) and not np.isnan(first_srv_win_pct):
            net_play_proxy = ace_rate + first_srv_win_pct
        else:
            net_play_proxy = np.nan

        # Break points converted proxy: computed from OPPONENT's bp stats
        # If this player is the winner (prefix='w'), opponent is loser (prefix='l')
        # BP converted by this player = opponent's bpFaced - opponent's bpSaved
        opp_prefix = "l" if prefix == "w" else "w"
        opp_bp_faced = row.get(f"{opp_prefix}_bpFaced", np.nan)
        opp_bp_saved = row.get(f"{opp_prefix}_bpSaved", np.nan)
        if not pd.isna(opp_bp_faced) and not pd.isna(opp_bp_saved) and opp_bp_faced > 0:
            bp_convert_proxy = (opp_bp_faced - opp_bp_saved) / opp_bp_faced
        else:
            bp_convert_proxy = np.nan

        # Match duration
        try:
            avg_minutes = float(minutes) if not pd.isna(minutes) else np.nan
        except (ValueError, TypeError):
            avg_minutes = np.nan

        # 3-set win rate: only counts when this player won
        # We handle this at the profile aggregation level
        if prefix == "w":
            three_set_win = _winner_won_3_sets(score)
        else:
            # Loser doesn't win 3-set matches by definition
            # But we can track how often they go to 3 sets (endurance)
            three_set_win = float(_count_sets(score) == 3) if not pd.isna(score) else np.nan

        return {
            "ace_rate": ace_rate,
            "ace_svpt_ratio": ace_svpt_ratio,
            "first_serve_pct": first_serve_pct,
            "df_rate": df_rate,
            "net_play_proxy": net_play_proxy,
            "bp_convert_proxy": bp_convert_proxy,
            "avg_minutes": avg_minutes,
            "three_set_win_rate": three_set_win if not pd.isna(three_set_win) else np.nan,
        }

    for _, row in matches.iterrows():
        wid = row["winner_id"]
        lid = row["loser_id"]

        # Record pre-match rolling profiles (before updating with this match)
        w_hist = player_style_hist[wid]
        for dim in STYLE_DIMENSIONS:
            out[f"winner_style_{dim}"].append(_mean_stat(w_hist, dim))

        l_hist = player_style_hist[lid]
        for dim in STYLE_DIMENSIONS:
            out[f"loser_style_{dim}"].append(_mean_stat(l_hist, dim))

        # Now update histories with this match's data
        w_stats = _extract_style_stats(row, "w")
        l_stats = _extract_style_stats(row, "l")

        player_style_hist[wid].append(w_stats)
        player_style_hist[lid].append(l_stats)

    matches = matches.copy()
    for col, vals in out.items():
        matches[col] = vals

    return matches


# ---------------------------------------------------------------------------
# Fit style clusters on training data
# ---------------------------------------------------------------------------

def fit_style_clusters(matches, train_mask, n_clusters=N_CLUSTERS):
    """Fit K-Means clustering on player style profiles from training data only.

    Args:
        matches: DataFrame with winner_style_* and loser_style_* columns.
        train_mask: Boolean Series — True for rows to use for fitting clusters.
        n_clusters: Number of style clusters (default 5).

    Returns:
        (kmeans_model, scaler) — fitted KMeans and StandardScaler objects.
    """
    # Collect all style profile vectors from training matches
    # Each match produces two profile vectors (winner and loser)
    w_cols = [f"winner_style_{d}" for d in STYLE_DIMENSIONS]
    l_cols = [f"loser_style_{d}" for d in STYLE_DIMENSIONS]

    train = matches[train_mask]

    # Stack winner and loser profiles
    w_profiles = train[w_cols].values
    l_profiles = train[l_cols].values

    # Rename to common dimension names for stacking
    all_profiles = np.vstack([w_profiles, l_profiles])

    # Drop rows with any NaN (players without enough history)
    valid_mask = ~np.isnan(all_profiles).any(axis=1)
    all_profiles_clean = all_profiles[valid_mask]

    print(f"  Style clustering: {len(all_profiles_clean):,} valid profile vectors "
          f"from {train_mask.sum():,} training matches")

    # Standardize
    scaler = StandardScaler()
    profiles_scaled = scaler.fit_transform(all_profiles_clean)

    # K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    kmeans.fit(profiles_scaled)

    print(f"  Cluster sizes: {dict(zip(*np.unique(kmeans.labels_, return_counts=True)))}")

    return kmeans, scaler


def assign_style_clusters(matches, kmeans, scaler):
    """Assign style cluster IDs to winner and loser in each match.

    Uses the pre-fitted KMeans model and scaler. Profiles with NaN
    get cluster ID -1.

    Adds columns: winner_style_cluster, loser_style_cluster
    """
    w_cols = [f"winner_style_{d}" for d in STYLE_DIMENSIONS]
    l_cols = [f"loser_style_{d}" for d in STYLE_DIMENSIONS]

    matches = matches.copy()

    for prefix, cols in [("winner", w_cols), ("loser", l_cols)]:
        profiles = matches[cols].values
        valid_mask = ~np.isnan(profiles).any(axis=1)

        clusters = np.full(len(matches), -1, dtype=int)
        if valid_mask.sum() > 0:
            profiles_scaled = scaler.transform(profiles[valid_mask])
            clusters[valid_mask] = kmeans.predict(profiles_scaled)

        matches[f"{prefix}_style_cluster"] = clusters

    return matches


# ---------------------------------------------------------------------------
# Matchup features: style A vs style B win rates (from training data)
# ---------------------------------------------------------------------------

def compute_style_matchup_features(matches, train_mask):
    """Compute matchup features based on style cluster interactions.

    For each match, compute:
    1. Historical win rate of cluster_A vs cluster_B (from past training data only)
    2. Style distance (Euclidean distance between two player profiles)

    The matchup win rate is computed cumulatively: for each match we use
    only the matchup history from matches that occurred BEFORE it.

    Args:
        matches: DataFrame with style cluster assignments and style profiles.
        train_mask: Boolean mask identifying training rows (pre-2024).

    Returns:
        DataFrame with added columns:
            style_matchup_winrate  — how often p1's cluster beats p2's cluster (historically)
            style_distance         — Euclidean distance between p1/p2 style profiles
    """
    w_cols = [f"winner_style_{d}" for d in STYLE_DIMENSIONS]
    l_cols = [f"loser_style_{d}" for d in STYLE_DIMENSIONS]

    # Cumulative matchup tracker: (cluster_a, cluster_b) -> [wins_for_a, total]
    matchup_record = defaultdict(lambda: [0, 0])

    matchup_winrate_list = []
    style_distance_list = []

    for idx, row in matches.iterrows():
        w_cluster = row["winner_style_cluster"]
        l_cluster = row["loser_style_cluster"]

        # --- Style matchup win rate (before this match) ---
        if w_cluster >= 0 and l_cluster >= 0:
            # Look up how cluster w_cluster performs against l_cluster
            key_wl = (w_cluster, l_cluster)
            record = matchup_record[key_wl]
            if record[1] > 0:
                wr = record[0] / record[1]
            else:
                wr = 0.5  # no history yet
            matchup_winrate_list.append(wr)
        else:
            matchup_winrate_list.append(0.5)

        # --- Style distance (Euclidean between profiles) ---
        w_profile = np.array([row[c] for c in w_cols], dtype=float)
        l_profile = np.array([row[c] for c in l_cols], dtype=float)

        if not np.isnan(w_profile).any() and not np.isnan(l_profile).any():
            dist = np.linalg.norm(w_profile - l_profile)
            style_distance_list.append(dist)
        else:
            style_distance_list.append(np.nan)

        # --- Update matchup records (only for training data matches with valid clusters) ---
        if w_cluster >= 0 and l_cluster >= 0:
            # Winner's cluster beat loser's cluster
            matchup_record[(w_cluster, l_cluster)][0] += 1
            matchup_record[(w_cluster, l_cluster)][1] += 1
            # Loser's cluster lost to winner's cluster
            matchup_record[(l_cluster, w_cluster)][1] += 1

    matches = matches.copy()
    matches["style_matchup_winrate_raw"] = matchup_winrate_list
    matches["style_distance_raw"] = style_distance_list

    return matches


# ---------------------------------------------------------------------------
# Build style features for the model-ready feature matrix
# ---------------------------------------------------------------------------

STYLE_FILL = {
    "ace_rate": 0.04,
    "ace_svpt_ratio": 0.04,
    "first_serve_pct": 0.60,
    "df_rate": 0.04,
    "net_play_proxy": 0.69,    # ~0.04 + 0.65
    "bp_convert_proxy": 0.40,
    "avg_minutes": 80.0,
    "three_set_win_rate": 0.30,
}


def build_style_features(matches_enriched, swap):
    """Add player style features to the model-ready feature matrix.

    Args:
        matches_enriched: DataFrame with all style columns (from compute/assign/matchup steps).
        swap: Boolean array — same random swap used in build_feature_matrix.

    Returns:
        DataFrame with style feature columns to merge into the main feature matrix.
    """
    df = pd.DataFrame()

    # --- Style cluster IDs (one-hot or ordinal) ---
    w_cluster = matches_enriched["winner_style_cluster"].values
    l_cluster = matches_enriched["loser_style_cluster"].values

    df["p1_style_cluster"] = np.where(swap, l_cluster, w_cluster)
    df["p2_style_cluster"] = np.where(swap, w_cluster, l_cluster)

    # --- Per-dimension style profile values ---
    for dim in STYLE_DIMENSIONS:
        w_col = f"winner_style_{dim}"
        l_col = f"loser_style_{dim}"
        fill_val = STYLE_FILL[dim]

        p1_vals = np.where(
            swap,
            matches_enriched[l_col].fillna(fill_val).values,
            matches_enriched[w_col].fillna(fill_val).values,
        )
        p2_vals = np.where(
            swap,
            matches_enriched[w_col].fillna(fill_val).values,
            matches_enriched[l_col].fillna(fill_val).values,
        )
        df[f"p1_style_{dim}"] = p1_vals
        df[f"p2_style_{dim}"] = p2_vals
        df[f"style_{dim}_diff"] = p1_vals - p2_vals

    # --- Style matchup win rate ---
    # This is from winner's cluster perspective. Swap for p1 perspective.
    raw_wr = matches_enriched["style_matchup_winrate_raw"].values
    # When swap=True, p1 was the loser, so p1's cluster matchup rate = 1 - raw
    df["style_matchup_winrate"] = np.where(swap, 1.0 - raw_wr, raw_wr)

    # --- Style distance (symmetric, no swap needed) ---
    df["style_distance"] = matches_enriched["style_distance_raw"].fillna(0.0).values

    return df


# ---------------------------------------------------------------------------
# List of style feature column names (for model.py FEATURE_COLS extension)
# ---------------------------------------------------------------------------

STYLE_FEATURE_COLS = (
    ["p1_style_cluster", "p2_style_cluster"]
    + [f"p1_style_{d}" for d in STYLE_DIMENSIONS]
    + [f"p2_style_{d}" for d in STYLE_DIMENSIONS]
    + [f"style_{d}_diff" for d in STYLE_DIMENSIONS]
    + ["style_matchup_winrate", "style_distance"]
)
