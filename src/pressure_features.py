"""Pressure performance features from MCP point-by-point data.

Computes per-player clutch/pressure metrics aggregated across charted matches:
  - Break point conversion rate (returning)
  - Break point save rate (serving)
  - Tiebreak win rate
  - Deciding set win rate
  - First strike rate (serve points won within 4 shots)
  - Clutch performance differential (break-point vs regular-point performance)

Uses the charting-w-points-*.csv files from the Match Charting Project.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

MCP_DIR = Path(__file__).parent.parent / "data" / "mcp"

# Minimum charted matches required to include a player
MIN_CHARTED_MATCHES = 5

# Pressure metric names
PRESSURE_METRICS = [
    "bp_conversion_rate",
    "bp_save_rate",
    "tiebreak_win_rate",
    "deciding_set_win_rate",
    "first_strike_rate",
    "clutch_differential",
]

# Feature column names for the model
PRESSURE_FEATURE_COLS = (
    [f"p1_pressure_{m}" for m in PRESSURE_METRICS]
    + [f"p2_pressure_{m}" for m in PRESSURE_METRICS]
    + [f"pressure_{m}_diff" for m in PRESSURE_METRICS]
)

# Break-point score patterns (from server perspective: server_score-returner_score)
# Break point = returner has a chance to win the game
BREAK_POINT_SCORES = {"30-40", "15-40", "0-40", "40-AD"}


def _count_rally_shots(rally_str):
    """Count the number of shots in a MCP rally string.

    The encoding uses digits (1-9) for shot direction, letters for shot type
    (f=forehand, b=backhand, r=slice, s=backhand slice, v=forehand volley, etc.),
    and special markers (* = unforced error, @ = forced error, # = winner).

    The serve is the first shot (a digit), then each subsequent shot begins
    with a shot-type letter.

    Returns:
        int: Number of shots in the rally (minimum 1 for the serve).
    """
    if pd.isna(rally_str) or not rally_str:
        return 0

    shot_types = set("fbrsvozmhijklpqtuy")
    n_shots = 1  # the serve itself
    for ch in rally_str[1:]:  # skip serve direction digit
        if ch in shot_types:
            n_shots += 1
    return n_shots


def _get_rally_string(row):
    """Get the active rally string for a point.

    If the first serve was a fault (short 1st value + 2nd column exists),
    use the 2nd column. Otherwise use the 1st column.

    Returns:
        str or None: The rally string for the point actually played.
    """
    first = row.get("1st", "")
    second = row.get("2nd", None)

    if pd.isna(first):
        first = ""

    # If 2nd serve exists, the 1st was a fault; use the 2nd serve rally
    if pd.notna(second) and second:
        return second

    # First serve went in; use the 1st column
    if first:
        return first

    return None


def _parse_match_id(match_id):
    """Parse a match_id into components.

    Format: YYYYMMDD-W-Tournament-Round-Player1_Name-Player2_Name

    Returns:
        dict with keys: date, tournament, round, player1, player2
    """
    parts = match_id.split("-")
    return {
        "date": parts[0],
        "tournament": parts[2],
        "round": parts[3],
        "player1": parts[4].replace("_", " "),
        "player2": parts[5].replace("_", " "),
    }


def _determine_match_winner(match_df):
    """Determine the match winner (1 or 2) from point-by-point data.

    In women's tennis (best of 3 sets), the winner is whoever reaches 2 sets first.
    We look at the final point to determine the winner.

    Returns:
        int: 1 or 2 indicating which player won the match.
    """
    last_row = match_df.iloc[-1]
    last_pt_winner = int(last_row["PtWinner"])

    # After the last point, the winner should have more sets
    # The set scores (Set1, Set2) reflect the score *before* the current point's game resolves
    # So we use the point winner of the last point as the match winner
    # (since the last point ends the match)
    set1 = int(last_row["Set1"])
    set2 = int(last_row["Set2"])

    # The match winner won the last point
    # If set scores are 1-1, the last point winner wins the deciding set -> match
    # If set scores are 1-0 (for either player), the last point winner wins the 2nd set
    return last_pt_winner


def _is_deciding_set(match_df):
    """Check if a match went to a deciding set (3rd set in best-of-3).

    A deciding set means both players won at least 1 set.
    """
    max_set1 = match_df["Set1"].max()
    max_set2 = match_df["Set2"].max()
    return max_set1 >= 1 and max_set2 >= 1


def _has_tiebreak(match_df):
    """Check if a match contained at least one tiebreak.

    A tiebreak occurs when games reach 6-6 in a set.
    """
    return ((match_df["Gm1"] == 6) & (match_df["Gm2"] == 6)).any()


def _get_tiebreak_results(match_df, match_info):
    """Get tiebreak results from a match.

    Returns:
        list of tuples: (player_name, won_tiebreak: bool) for each tiebreak
    """
    results = []
    tb_points = match_df[(match_df["Gm1"] == 6) & (match_df["Gm2"] == 6)]

    if len(tb_points) == 0:
        return results

    # Group tiebreak points by set (Set1+Set2 combination)
    for (s1, s2), tb_set in tb_points.groupby(["Set1", "Set2"]):
        # The last point of the tiebreak determines the winner
        last_tb_pt = tb_set.iloc[-1]
        tb_winner = int(last_tb_pt["PtWinner"])

        p1_name = match_info["player1"]
        p2_name = match_info["player2"]

        results.append((p1_name, tb_winner == 1))
        results.append((p2_name, tb_winner == 2))

    return results


def compute_pressure_profiles(cutoff_date=None):
    """Load all point-by-point files and compute per-player pressure metrics.

    Args:
        cutoff_date: If provided (string like "20240101"), only include MCP matches
                     with match_id date before this cutoff to prevent data leakage.

    Returns:
        DataFrame indexed by player name with pressure metric columns.
        Only includes players with >= MIN_CHARTED_MATCHES charted matches.
    """
    # Load all point-by-point files
    point_files = [
        MCP_DIR / "charting-w-points-to-2009.csv",
        MCP_DIR / "charting-w-points-2010s.csv",
        MCP_DIR / "charting-w-points-2020s.csv",
    ]

    frames = []
    for f in point_files:
        if f.exists():
            df = pd.read_csv(f, low_memory=False)
            frames.append(df)
            print(f"  Loaded {f.name}: {df['match_id'].nunique()} matches, {len(df)} points")

    if not frames:
        print("No point-by-point files found!")
        return pd.DataFrame()

    all_points = pd.concat(frames, ignore_index=True)

    # Apply cutoff date filter
    if cutoff_date is not None:
        match_dates = all_points["match_id"].str[:8]
        before_cutoff = match_dates < cutoff_date
        n_before = all_points.loc[before_cutoff, "match_id"].nunique()
        n_total = all_points["match_id"].nunique()
        all_points = all_points[before_cutoff].copy()
        print(f"  Cutoff {cutoff_date}: {n_before}/{n_total} matches retained")
    else:
        print(f"  Total: {all_points['match_id'].nunique()} matches, {len(all_points)} points")

    # Per-player accumulators
    player_bp_serving = defaultdict(lambda: {"faced": 0, "saved": 0})
    player_bp_returning = defaultdict(lambda: {"faced": 0, "converted": 0})
    player_regular_serving = defaultdict(lambda: {"total": 0, "won": 0})
    player_regular_returning = defaultdict(lambda: {"total": 0, "won": 0})
    player_first_strike = defaultdict(lambda: {"serve_pts": 0, "first_strike_won": 0})
    player_tiebreaks = defaultdict(lambda: {"played": 0, "won": 0})
    player_deciding_sets = defaultdict(lambda: {"played": 0, "won": 0})
    player_match_count = defaultdict(int)

    # Process each match
    match_ids = all_points["match_id"].unique()
    print(f"\nProcessing {len(match_ids)} matches...")

    for match_id in match_ids:
        match_df = all_points[all_points["match_id"] == match_id].copy()
        match_info = _parse_match_id(match_id)
        p1_name = match_info["player1"]
        p2_name = match_info["player2"]

        player_match_count[p1_name] += 1
        player_match_count[p2_name] += 1

        # Determine match winner
        match_winner = _determine_match_winner(match_df)

        # --- Deciding set analysis ---
        if _is_deciding_set(match_df):
            player_deciding_sets[p1_name]["played"] += 1
            player_deciding_sets[p2_name]["played"] += 1
            if match_winner == 1:
                player_deciding_sets[p1_name]["won"] += 1
            else:
                player_deciding_sets[p2_name]["won"] += 1

        # --- Tiebreak analysis ---
        tb_results = _get_tiebreak_results(match_df, match_info)
        for player_name, won in tb_results:
            player_tiebreaks[player_name]["played"] += 1
            if won:
                player_tiebreaks[player_name]["won"] += 1

        # --- Point-level analysis ---
        for _, pt in match_df.iterrows():
            svr = int(pt["Svr"])
            pt_winner = int(pt["PtWinner"])
            pts_score = str(pt["Pts"]) if pd.notna(pt["Pts"]) else ""
            gm1 = int(pt["Gm1"])
            gm2 = int(pt["Gm2"])

            # Determine server and returner names
            if svr == 1:
                server_name = p1_name
                returner_name = p2_name
            else:
                server_name = p2_name
                returner_name = p1_name

            server_won = (pt_winner == svr)

            # Skip tiebreak points for break-point analysis (no breaks in tiebreaks)
            is_tiebreak = (gm1 == 6 and gm2 == 6)

            if not is_tiebreak:
                is_break_point = pts_score in BREAK_POINT_SCORES

                if is_break_point:
                    # Server facing break point
                    player_bp_serving[server_name]["faced"] += 1
                    if server_won:
                        player_bp_serving[server_name]["saved"] += 1

                    # Returner has break point opportunity
                    player_bp_returning[returner_name]["faced"] += 1
                    if not server_won:
                        player_bp_returning[returner_name]["converted"] += 1
                else:
                    # Regular point (non-break-point)
                    player_regular_serving[server_name]["total"] += 1
                    if server_won:
                        player_regular_serving[server_name]["won"] += 1

                    player_regular_returning[returner_name]["total"] += 1
                    if not server_won:
                        player_regular_returning[returner_name]["won"] += 1

            # --- First strike analysis (serve points won in <= 4 shots) ---
            if svr == int(pt["Svr"]):  # server's service point
                rally = _get_rally_string(pt)
                if rally:
                    n_shots = _count_rally_shots(rally)
                    player_first_strike[server_name]["serve_pts"] += 1
                    if server_won and n_shots <= 4:
                        player_first_strike[server_name]["first_strike_won"] += 1

    # --- Build profiles ---
    all_players = set(player_match_count.keys())
    print(f"Total unique players: {len(all_players)}")

    profiles = []
    for player in all_players:
        n_matches = player_match_count[player]
        if n_matches < MIN_CHARTED_MATCHES:
            continue

        # Break point conversion rate (returning)
        bp_ret = player_bp_returning[player]
        bp_conversion = (
            bp_ret["converted"] / bp_ret["faced"]
            if bp_ret["faced"] > 0
            else np.nan
        )

        # Break point save rate (serving)
        bp_srv = player_bp_serving[player]
        bp_save = (
            bp_srv["saved"] / bp_srv["faced"]
            if bp_srv["faced"] > 0
            else np.nan
        )

        # Tiebreak win rate
        tb = player_tiebreaks[player]
        tb_win_rate = tb["won"] / tb["played"] if tb["played"] > 0 else np.nan

        # Deciding set win rate
        ds = player_deciding_sets[player]
        ds_win_rate = ds["won"] / ds["played"] if ds["played"] > 0 else np.nan

        # First strike rate
        fs = player_first_strike[player]
        first_strike = (
            fs["first_strike_won"] / fs["serve_pts"]
            if fs["serve_pts"] > 0
            else np.nan
        )

        # Clutch differential: break-point performance minus regular-point performance
        # Serving: BP save rate - regular serve point win rate
        reg_srv = player_regular_serving[player]
        reg_srv_pct = (
            reg_srv["won"] / reg_srv["total"] if reg_srv["total"] > 0 else np.nan
        )

        # Returning: BP conversion rate - regular return point win rate
        reg_ret = player_regular_returning[player]
        reg_ret_pct = (
            reg_ret["won"] / reg_ret["total"] if reg_ret["total"] > 0 else np.nan
        )

        # Combined clutch differential (average of serving and returning clutch)
        clutch_srv = (bp_save - reg_srv_pct) if (not np.isnan(bp_save) and not np.isnan(reg_srv_pct)) else np.nan
        clutch_ret = (bp_conversion - reg_ret_pct) if (not np.isnan(bp_conversion) and not np.isnan(reg_ret_pct)) else np.nan

        if not np.isnan(clutch_srv) and not np.isnan(clutch_ret):
            clutch_diff = (clutch_srv + clutch_ret) / 2.0
        elif not np.isnan(clutch_srv):
            clutch_diff = clutch_srv
        elif not np.isnan(clutch_ret):
            clutch_diff = clutch_ret
        else:
            clutch_diff = np.nan

        profiles.append({
            "player": player,
            "charted_matches": n_matches,
            "bp_conversion_rate": bp_conversion,
            "bp_save_rate": bp_save,
            "tiebreak_win_rate": tb_win_rate,
            "deciding_set_win_rate": ds_win_rate,
            "first_strike_rate": first_strike,
            "clutch_differential": clutch_diff,
            # Supporting stats for diagnostics
            "bp_faced_serving": bp_srv["faced"],
            "bp_faced_returning": bp_ret["faced"],
            "tiebreaks_played": tb["played"],
            "deciding_sets_played": ds["played"],
        })

    profiles_df = pd.DataFrame(profiles).set_index("player")
    print(f"Final pressure profiles: {len(profiles_df)} players (>= {MIN_CHARTED_MATCHES} charted matches)")
    print(f"\nProfile summary:")
    print(profiles_df[PRESSURE_METRICS].describe().round(4).to_string())

    return profiles_df


def add_pressure_features(feature_matrix, matches, profiles_df):
    """Add pressure features to an existing feature matrix.

    Args:
        feature_matrix: DataFrame from build_feature_matrix() with target, tourney_date, etc.
        matches: Original matches DataFrame (before feature engineering) — needed for player names.
        profiles_df: Player profiles DataFrame from compute_pressure_profiles().

    Returns:
        feature_matrix with pressure feature columns added.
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

    for metric in PRESSURE_METRICS:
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

        feature_matrix[f"p1_pressure_{metric}"] = p1_arr
        feature_matrix[f"p2_pressure_{metric}"] = p2_arr
        feature_matrix[f"pressure_{metric}_diff"] = p1_arr - p2_arr

    return feature_matrix


def get_pressure_coverage(feature_matrix):
    """Report how many matches have pressure data for both players."""
    metric = PRESSURE_METRICS[0]
    p1_col = f"p1_pressure_{metric}"
    p2_col = f"p2_pressure_{metric}"

    both_have = feature_matrix[p1_col].notna() & feature_matrix[p2_col].notna()
    p1_has = feature_matrix[p1_col].notna()
    p2_has = feature_matrix[p2_col].notna()
    either_has = p1_has | p2_has

    return {
        "total": len(feature_matrix),
        "both_players": int(both_have.sum()),
        "p1_only": int((p1_has & ~p2_has).sum()),
        "p2_only": int((p2_has & ~p1_has).sum()),
        "neither": int((~either_has).sum()),
        "both_pct": float(both_have.mean() * 100),
    }


if __name__ == "__main__":
    # Quick test: build profiles and show summary
    profiles = compute_pressure_profiles()
    print("\nTop 15 players by charted match count:")
    print(
        profiles.nlargest(15, "charted_matches")[
            ["charted_matches"] + PRESSURE_METRICS
        ]
        .round(4)
        .to_string()
    )
