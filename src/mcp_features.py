"""Player style profiles from Match Charting Project data.

Builds static per-player style metrics aggregated across all charted matches,
then creates match-level features (p1/p2 values + diffs) for model training.

Uses only 'Total' rows from each MCP file to get match-level aggregates,
then averages across all of a player's charted matches.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import entropy as scipy_entropy


MCP_DIR = Path(__file__).parent.parent / "data" / "mcp"

# Minimum charted matches required to build a player profile
MIN_CHARTED_MATCHES = 3

# Style metric names (used for feature column generation)
STYLE_METRICS = [
    "winner_rate",
    "fh_winner_pct",
    "ue_rate",
    "fh_ue_pct",
    "first_serve_pct",
    "first_serve_win_pct",
    "bp_save_rate",
    "return_win_rate",
    "net_approach_rate",
    "net_win_rate",
    "serve_variety",
    "rally_dominance",
]

# Feature column names for the model
MCP_FEATURE_COLS = (
    [f"p1_mcp_{m}" for m in STYLE_METRICS]
    + [f"p2_mcp_{m}" for m in STYLE_METRICS]
    + [f"mcp_{m}_diff" for m in STYLE_METRICS]
)


def _safe_div(num, den):
    """Safe division returning NaN when denominator is 0 or either value is NaN."""
    if pd.isna(num) or pd.isna(den) or den == 0:
        return np.nan
    return num / den


def _serve_direction_entropy(row):
    """Compute Shannon entropy of serve direction distribution.

    Higher entropy = more variety/unpredictability in serve placement.
    """
    counts = [
        row.get("deuce_wide", 0),
        row.get("deuce_middle", 0),
        row.get("deuce_t", 0),
        row.get("ad_wide", 0),
        row.get("ad_middle", 0),
        row.get("ad_t", 0),
    ]
    counts = [max(0, c) if not pd.isna(c) else 0 for c in counts]
    total = sum(counts)
    if total == 0:
        return np.nan
    probs = [c / total for c in counts]
    return scipy_entropy(probs)  # natural log base


def _filter_by_cutoff(df, cutoff_date):
    """Filter DataFrame to only include matches before cutoff_date.

    Args:
        df: DataFrame with a 'match_id' column where the first 8 chars are YYYYMMDD.
        cutoff_date: String like "20240101". If None, no filtering is applied.

    Returns:
        Filtered DataFrame.
    """
    if cutoff_date is None:
        return df
    match_dates = df["match_id"].str[:8]
    return df[match_dates < cutoff_date].copy()


def load_overview_profiles(cutoff_date=None):
    """Load Overview data and compute per-player style metrics.

    Args:
        cutoff_date: If provided, only include matches before this date (YYYYMMDD string).

    Returns dict: player_name -> list of per-match metric dicts.
    """
    path = MCP_DIR / "charting-w-stats-Overview.csv"
    df = pd.read_csv(path)
    df = _filter_by_cutoff(df, cutoff_date)
    total = df[df["set"] == "Total"].copy()

    player_matches = {}  # player -> list of dicts

    for _, row in total.iterrows():
        player = row["player"]
        winners = row.get("winners", 0)
        winners_fh = row.get("winners_fh", 0)
        unforced = row.get("unforced", 0)
        unforced_fh = row.get("unforced_fh", 0)
        return_pts = row.get("return_pts", 0)
        first_in = row.get("first_in", 0)
        serve_pts = row.get("serve_pts", 0)
        first_won = row.get("first_won", 0)
        bp_saved = row.get("bp_saved", 0)
        bk_pts = row.get("bk_pts", 0)
        return_pts_won = row.get("return_pts_won", 0)

        stats = {
            "winner_rate": _safe_div(winners, winners + unforced),
            "fh_winner_pct": _safe_div(winners_fh, winners),
            "ue_rate": _safe_div(unforced, return_pts) if return_pts > 0 else np.nan,
            "fh_ue_pct": _safe_div(unforced_fh, unforced),
            "first_serve_pct": _safe_div(first_in, serve_pts),
            "first_serve_win_pct": _safe_div(first_won, first_in),
            "bp_save_rate": _safe_div(bp_saved, bk_pts),
            "return_win_rate": _safe_div(return_pts_won, return_pts),
        }

        if player not in player_matches:
            player_matches[player] = []
        player_matches[player].append(stats)

    return player_matches


def load_netpoints_profiles(cutoff_date=None):
    """Load NetPoints data and compute per-player net play metrics.

    Args:
        cutoff_date: If provided, only include matches before this date (YYYYMMDD string).

    Returns dict: player_name -> list of per-match metric dicts.
    """
    path = MCP_DIR / "charting-w-stats-NetPoints.csv"
    df = pd.read_csv(path)
    df = _filter_by_cutoff(df, cutoff_date)
    # Filter to 'NetPoints' row type (the main net points row, not Approach/Rallies)
    net = df[df["row"] == "NetPoints"].copy()

    player_matches = {}

    for _, row in net.iterrows():
        player = row["player"]
        net_pts = row.get("net_pts", 0)
        pts_won = row.get("pts_won", 0)
        total_shots = row.get("total_shots", 0)

        stats = {
            "net_approach_rate": _safe_div(net_pts, total_shots),
            "net_win_rate": _safe_div(pts_won, net_pts),
        }

        if player not in player_matches:
            player_matches[player] = []
        player_matches[player].append(stats)

    return player_matches


def load_serve_direction_profiles(cutoff_date=None):
    """Load ServeDirection data and compute serve variety per player.

    Args:
        cutoff_date: If provided, only include matches before this date (YYYYMMDD string).

    Returns dict: player_name -> list of per-match metric dicts.
    """
    path = MCP_DIR / "charting-w-stats-ServeDirection.csv"
    df = pd.read_csv(path)
    df = _filter_by_cutoff(df, cutoff_date)
    total = df[df["row"] == "Total"].copy()

    player_matches = {}

    for _, row in total.iterrows():
        player = row["player"]
        stats = {
            "serve_variety": _serve_direction_entropy(row),
        }

        if player not in player_matches:
            player_matches[player] = []
        player_matches[player].append(stats)

    return player_matches


def load_rally_profiles(cutoff_date=None):
    """Load Rally data and compute rally dominance per player.

    Rally data has server and returner columns. For each match Total row:
    - server's rally stats are in pl1_winners, pl1_unforced
    - returner's rally stats are in pl2_winners, pl2_unforced

    Args:
        cutoff_date: If provided, only include matches before this date (YYYYMMDD string).

    Returns dict: player_name -> list of per-match metric dicts.
    """
    path = MCP_DIR / "charting-w-stats-Rally.csv"
    df = pd.read_csv(path)
    df = _filter_by_cutoff(df, cutoff_date)
    total = df[df["row"] == "Total"].copy()

    player_matches = {}

    for _, row in total.iterrows():
        server = row["server"]
        returner = row["returner"]

        # Server's rally dominance
        server_winners = row.get("pl1_winners", 0)
        server_unforced = row.get("pl1_unforced", 0)
        server_dom = _safe_div(server_winners, server_winners + server_unforced)

        # Returner's rally dominance
        returner_winners = row.get("pl2_winners", 0)
        returner_unforced = row.get("pl2_unforced", 0)
        returner_dom = _safe_div(returner_winners, returner_winners + returner_unforced)

        # Add to server's profile
        if server not in player_matches:
            player_matches[server] = []
        player_matches[server].append({"rally_dominance": server_dom})

        # Add to returner's profile
        if returner not in player_matches:
            player_matches[returner] = []
        player_matches[returner].append({"rally_dominance": returner_dom})

    return player_matches


def build_player_profiles(cutoff_date=None):
    """Build aggregated player style profiles from all MCP data sources.

    Args:
        cutoff_date: If provided (string like "20240101"), only include MCP matches
                     with match_id date before this cutoff. This prevents data leakage
                     when testing on matches after the cutoff date.
                     If None, all matches are used (backward compatible).

    Returns:
        DataFrame indexed by player name, with one column per style metric.
        Only includes players with >= MIN_CHARTED_MATCHES charted matches.
    """
    if cutoff_date:
        print(f"Loading MCP data (cutoff_date={cutoff_date})...")
    else:
        print("Loading MCP data...")

    # Load per-source profiles (filtered by cutoff if provided)
    overview = load_overview_profiles(cutoff_date)
    netpoints = load_netpoints_profiles(cutoff_date)
    serve_dir = load_serve_direction_profiles(cutoff_date)
    rally = load_rally_profiles(cutoff_date)

    print(f"  Overview: {len(overview)} players")
    print(f"  NetPoints: {len(netpoints)} players")
    print(f"  ServeDirection: {len(serve_dir)} players")
    print(f"  Rally: {len(rally)} players")

    # Get all unique player names across sources
    all_players = set(overview.keys()) | set(netpoints.keys()) | set(serve_dir.keys()) | set(rally.keys())
    print(f"  Total unique players across all sources: {len(all_players)}")

    profiles = []
    for player in all_players:
        # Overview metrics (most comprehensive, use as match count reference)
        ov_matches = overview.get(player, [])
        np_matches = netpoints.get(player, [])
        sd_matches = serve_dir.get(player, [])
        rl_matches = rally.get(player, [])

        # Require minimum matches from Overview (the most populated source)
        n_matches = len(ov_matches)
        if n_matches < MIN_CHARTED_MATCHES:
            continue

        profile = {"player": player, "mcp_match_count": n_matches}

        # Average Overview metrics across matches
        for metric in ["winner_rate", "fh_winner_pct", "ue_rate", "fh_ue_pct",
                        "first_serve_pct", "first_serve_win_pct", "bp_save_rate",
                        "return_win_rate"]:
            vals = [m[metric] for m in ov_matches if not pd.isna(m.get(metric, np.nan))]
            profile[metric] = np.mean(vals) if vals else np.nan

        # Average NetPoints metrics
        for metric in ["net_approach_rate", "net_win_rate"]:
            vals = [m[metric] for m in np_matches if not pd.isna(m.get(metric, np.nan))]
            profile[metric] = np.mean(vals) if vals else np.nan

        # Average ServeDirection metrics
        for metric in ["serve_variety"]:
            vals = [m[metric] for m in sd_matches if not pd.isna(m.get(metric, np.nan))]
            profile[metric] = np.mean(vals) if vals else np.nan

        # Average Rally metrics
        for metric in ["rally_dominance"]:
            vals = [m[metric] for m in rl_matches if not pd.isna(m.get(metric, np.nan))]
            profile[metric] = np.mean(vals) if vals else np.nan

        profiles.append(profile)

    profiles_df = pd.DataFrame(profiles).set_index("player")
    print(f"\nFinal player profiles: {len(profiles_df)} players (>= {MIN_CHARTED_MATCHES} charted matches)")
    print(f"Style metrics computed: {STYLE_METRICS}")
    print(f"\nProfile summary:")
    print(profiles_df[STYLE_METRICS].describe().round(4).to_string())

    return profiles_df


def add_mcp_features(feature_matrix, matches, profiles_df):
    """Add MCP style features to an existing feature matrix.

    Args:
        feature_matrix: DataFrame from build_feature_matrix() with target, tourney_date, etc.
        matches: Original matches DataFrame (before feature engineering) — needed for player names.
        profiles_df: Player profiles DataFrame from build_player_profiles().

    Returns:
        feature_matrix with MCP feature columns added.
    """
    # Reconstruct the same random swap used in build_feature_matrix
    rng = np.random.RandomState(42)
    swap = rng.randint(0, 2, size=len(matches)).astype(bool)

    # Get player names
    winner_names = matches["winner_name"].values
    loser_names = matches["loser_name"].values

    # p1/p2 assignment (same logic as build_feature_matrix)
    p1_names = np.where(swap, loser_names, winner_names)
    p2_names = np.where(swap, winner_names, loser_names)

    # Look up profiles
    profile_index = set(profiles_df.index)

    for metric in STYLE_METRICS:
        p1_vals = []
        p2_vals = []
        for i in range(len(matches)):
            p1_name = p1_names[i]
            p2_name = p2_names[i]

            if p1_name in profile_index:
                p1_vals.append(profiles_df.loc[p1_name, metric])
            else:
                p1_vals.append(np.nan)

            if p2_name in profile_index:
                p2_vals.append(profiles_df.loc[p2_name, metric])
            else:
                p2_vals.append(np.nan)

        p1_arr = np.array(p1_vals, dtype=float)
        p2_arr = np.array(p2_vals, dtype=float)

        feature_matrix[f"p1_mcp_{metric}"] = p1_arr
        feature_matrix[f"p2_mcp_{metric}"] = p2_arr
        feature_matrix[f"mcp_{metric}_diff"] = p1_arr - p2_arr

    return feature_matrix


def get_mcp_coverage(feature_matrix):
    """Report how many matches have MCP data for both players."""
    # Check if both p1 and p2 have non-NaN values for the first metric
    metric = STYLE_METRICS[0]
    p1_col = f"p1_mcp_{metric}"
    p2_col = f"p2_mcp_{metric}"

    both_have = feature_matrix[p1_col].notna() & feature_matrix[p2_col].notna()
    p1_has = feature_matrix[p1_col].notna()
    p2_has = feature_matrix[p2_col].notna()
    either_has = p1_has | p2_has

    return {
        "total": len(feature_matrix),
        "both_players": both_have.sum(),
        "p1_only": (p1_has & ~p2_has).sum(),
        "p2_only": (p2_has & ~p1_has).sum(),
        "neither": (~either_has).sum(),
        "both_pct": both_have.mean() * 100,
    }


if __name__ == "__main__":
    # Quick test: build profiles and show summary
    profiles = build_player_profiles()
    print("\nTop 15 players by charted match count:")
    print(profiles.nlargest(15, "mcp_match_count")[["mcp_match_count"] + STYLE_METRICS].round(4).to_string())
