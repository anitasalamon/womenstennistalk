"""Rally-length profile features for WTA match prediction.

Builds per-player (and per-surface) profiles from MCP Rally stats,
capturing how players perform at different rally lengths:
  - Short rallies (1-3 shots): serve/return weapons
  - Medium rallies (4-6 shots): transition game
  - Long rallies (7+ shots): grinding/endurance

Style metrics computed per rally bucket:
  - win_rate: points won / points played
  - pts_share: fraction of total points in this bucket (rally preference)
  - winner_rate: winners / points played (finishing ability)
  - error_rate: unforced errors / points played (error proneness)

Player profiles are averages across their charted matches. Surface-specific
profiles are used when available (>= 3 matches), with overall fallback.
"""

import numpy as np
import pandas as pd
from pathlib import Path

MCP_DIR = Path(__file__).parent.parent / "data" / "mcp"

MIN_MATCHES = 3  # minimum charted matches for a profile

RALLY_BUCKETS = ["1-3", "4-6", "7+"]  # merge 7-9 and 10+ for stability

# Style metrics per bucket
RALLY_METRICS = ["win_rate", "pts_share", "winner_rate", "error_rate"]

# Feature columns: diff between p1 and p2 for each bucket x metric
RALLY_DIFF_COLS = [
    f"rally_{bucket}_{metric}_diff"
    for bucket in ["short", "med", "long"]
    for metric in RALLY_METRICS
]


def _filter_by_cutoff(df, cutoff_date):
    """Filter to matches before cutoff_date (YYYYMMDD string)."""
    if cutoff_date is None:
        return df
    match_dates = df["match_id"].str[:8]
    return df[match_dates < cutoff_date].copy()


def _compute_player_rally_stats(player_rows):
    """Compute rally metrics for one player from their rally rows.

    Args:
        player_rows: DataFrame of rally rows for one player in one match.
                     Has rows for buckets '1-3', '4-6', '7-9', '10' (as server).
                     pl1 = server stats, pl2 = returner stats.

    Returns:
        dict with metrics per bucket, or None if data is insufficient.
    """
    # The rally data is structured per (server, returner, bucket).
    # When player X serves: pl1 = X's stats, pl2 = opponent's stats.
    # We want X's stats both as server and returner.
    # The data has separate rows for X serving and X returning.
    # Total row aggregates both serving and returning.

    total = player_rows[player_rows["row"] == "Total"]
    if len(total) == 0:
        return None
    total_pts = total["pts"].sum()
    if total_pts == 0:
        return None

    stats = {}
    bucket_map = {
        "1-3": ("short", ["1-3"]),
        "4-6": ("med", ["4-6"]),
        "7+": ("long", ["7-9", "10"]),
    }

    for bucket_name, (label, row_values) in bucket_map.items():
        bucket_rows = player_rows[player_rows["row"].isin(row_values)]
        pts = bucket_rows["pts"].sum()
        won = bucket_rows["pl1_won"].sum()
        winners = bucket_rows["pl1_winners"].sum()
        errors = bucket_rows["pl1_unforced"].sum()

        if pts > 0:
            stats[f"{label}_win_rate"] = won / pts
            stats[f"{label}_pts_share"] = pts / total_pts
            stats[f"{label}_winner_rate"] = winners / pts
            stats[f"{label}_error_rate"] = errors / pts
        else:
            stats[f"{label}_win_rate"] = np.nan
            stats[f"{label}_pts_share"] = 0.0
            stats[f"{label}_winner_rate"] = np.nan
            stats[f"{label}_error_rate"] = np.nan

    return stats


def build_rally_profiles(cutoff_date=None):
    """Build per-player (and per-surface) rally profiles from MCP Rally data.

    Args:
        cutoff_date: If provided (e.g. "20240101"), only use matches before this date.

    Returns:
        (surface_profiles, overall_profiles) where:
        - surface_profiles[surface][player] -> dict of averaged rally metrics
        - overall_profiles[player] -> dict of averaged rally metrics (fallback)
    """
    rally = pd.read_csv(MCP_DIR / "charting-w-stats-Rally.csv")
    rally = _filter_by_cutoff(rally, cutoff_date)

    matches = pd.read_csv(MCP_DIR / "charting-w-matches.csv")
    matches = matches[matches["Surface"].isin(["Hard", "Clay", "Grass"])]
    surface_map = matches.set_index("match_id")["Surface"].to_dict()

    # Only keep rally rows for matches with surface info
    rally = rally[rally["match_id"].isin(surface_map)].copy()
    rally["surface"] = rally["match_id"].map(surface_map)

    print(f"Rally data: {rally['match_id'].nunique()} matches, "
          f"{len(rally)} rows")

    # For each match, compute stats per player.
    # A player appears as both server (pl1) and returner (pl2).
    # When player is server: server=player, pl1=their stats.
    # When player is returner: returner=player, pl2=their stats.
    # We combine both perspectives into one profile per match.

    match_profiles = []  # (player, surface, match_id, stats_dict)

    for match_id, match_data in rally.groupby("match_id"):
        surface = match_data["surface"].iloc[0]
        players = set(match_data["server"].unique()) | set(
            match_data["returner"].unique()
        )

        for player in players:
            # Rows where this player is the server (their stats are pl1)
            as_server = match_data[match_data["server"] == player]
            # Rows where this player is the returner (their stats are pl2)
            as_returner = match_data[match_data["returner"] == player]

            # Aggregate: sum pts/won/winners/errors across both roles
            bucket_map = {
                "short": ["1-3"],
                "med": ["4-6"],
                "long": ["7-9", "10"],
            }

            total_pts_all = 0
            bucket_data = {}

            for label, row_values in bucket_map.items():
                # As server: pl1 stats
                sv = as_server[as_server["row"].isin(row_values)]
                pts_sv = sv["pts"].sum()
                won_sv = sv["pl1_won"].sum()
                winners_sv = sv["pl1_winners"].sum()
                errors_sv = sv["pl1_unforced"].sum()

                # As returner: pl2 stats
                rt = as_returner[as_returner["row"].isin(row_values)]
                pts_rt = rt["pts"].sum()
                won_rt = rt["pl2_won"].sum()
                winners_rt = rt["pl2_winners"].sum()
                errors_rt = rt["pl2_unforced"].sum()

                pts = pts_sv + pts_rt
                won = won_sv + won_rt
                winners = winners_sv + winners_rt
                errors = errors_sv + errors_rt

                total_pts_all += pts
                bucket_data[label] = (pts, won, winners, errors)

            if total_pts_all == 0:
                continue

            stats = {}
            for label, (pts, won, winners, errors) in bucket_data.items():
                if pts > 0:
                    stats[f"{label}_win_rate"] = won / pts
                    stats[f"{label}_pts_share"] = pts / total_pts_all
                    stats[f"{label}_winner_rate"] = winners / pts
                    stats[f"{label}_error_rate"] = errors / pts
                else:
                    for m in RALLY_METRICS:
                        stats[f"{label}_{m}"] = np.nan

            match_profiles.append((player, surface, match_id, stats))

    profiles_df = pd.DataFrame(
        [(p, s, m, stats) for p, s, m, stats in match_profiles],
        columns=["player", "surface", "match_id", "stats"],
    )

    # Expand stats dict into columns
    stats_expanded = pd.json_normalize(profiles_df["stats"])
    profiles_df = pd.concat(
        [profiles_df[["player", "surface", "match_id"]], stats_expanded], axis=1
    )

    metric_cols = [c for c in stats_expanded.columns]

    # Build surface-specific profiles
    surface_profiles = {}
    for surface in ["Hard", "Clay", "Grass"]:
        surf_data = profiles_df[profiles_df["surface"] == surface]
        surface_profiles[surface] = {}
        for player, grp in surf_data.groupby("player"):
            n = grp["match_id"].nunique()
            if n < MIN_MATCHES:
                continue
            profile = {"match_count": n}
            for col in metric_cols:
                vals = grp[col].dropna()
                profile[col] = vals.mean() if len(vals) > 0 else np.nan
            surface_profiles[surface][player] = profile

        print(f"  {surface}: {len(surface_profiles[surface])} players "
              f"(>= {MIN_MATCHES} matches)")

    # Build overall profiles (fallback)
    overall_profiles = {}
    for player, grp in profiles_df.groupby("player"):
        n = grp["match_id"].nunique()
        if n < MIN_MATCHES:
            continue
        profile = {"match_count": n}
        for col in metric_cols:
            vals = grp[col].dropna()
            profile[col] = vals.mean() if len(vals) > 0 else np.nan
        overall_profiles[player] = profile

    print(f"  Overall fallback: {len(overall_profiles)} players")

    return surface_profiles, overall_profiles


def _lookup_rally_profile(player, surface, surface_profiles, overall_profiles):
    """Look up a player's rally profile. Surface-specific first, then overall."""
    prof = surface_profiles.get(surface, {}).get(player)
    if prof is not None:
        return prof
    return overall_profiles.get(player)


def add_rally_features(feature_matrix, matches, surface_profiles, overall_profiles):
    """Add rally profile diff features to the feature matrix.

    For each match, looks up both players' rally profiles (surface-specific
    with overall fallback) and computes diffs for each metric.
    """
    rng = np.random.RandomState(42)
    swap = rng.randint(0, 2, size=len(matches)).astype(bool)

    winner_names = matches["winner_name"].values
    loser_names = matches["loser_name"].values
    surfaces = matches["surface"].values

    p1_names = np.where(swap, loser_names, winner_names)
    p2_names = np.where(swap, winner_names, loser_names)

    # Metric columns in the profile dicts
    metric_keys = [
        f"{label}_{metric}"
        for label in ["short", "med", "long"]
        for metric in RALLY_METRICS
    ]

    # Pre-allocate
    diff_arrays = {k: np.full(len(matches), np.nan) for k in metric_keys}
    coverage = {"surface": 0, "overall": 0, "missing": 0}

    for i in range(len(matches)):
        surf = surfaces[i]
        if pd.isna(surf):
            surf = "Hard"

        p1_prof = _lookup_rally_profile(p1_names[i], surf, surface_profiles,
                                         overall_profiles)
        p2_prof = _lookup_rally_profile(p2_names[i], surf, surface_profiles,
                                         overall_profiles)

        if p1_prof is not None and p2_prof is not None:
            coverage["surface" if surf in surface_profiles and
                     p1_names[i] in surface_profiles.get(surf, {}) else "overall"] += 1
        else:
            coverage["missing"] += 1

        for key in metric_keys:
            p1_val = p1_prof.get(key, np.nan) if p1_prof else np.nan
            p2_val = p2_prof.get(key, np.nan) if p2_prof else np.nan
            diff_arrays[key][i] = p1_val - p2_val

    # Add to feature matrix
    fm = feature_matrix.copy()
    label_map = {"short": "short", "med": "med", "long": "long"}
    for key in metric_keys:
        col_name = f"rally_{key}_diff"
        fm[col_name] = diff_arrays[key]

    total = len(matches)
    both = coverage["surface"] + coverage["overall"]
    print(f"\nRally feature coverage:")
    print(f"  Both players have data: {both}/{total} ({both/total*100:.1f}%)")
    print(f"  Missing (>= 1 player no data): {coverage['missing']} "
          f"({coverage['missing']/total*100:.1f}%)")

    return fm


if __name__ == "__main__":
    surf_prof, overall_prof = build_rally_profiles()

    # Show sample profiles
    print("\n--- Sample rally profiles ---")
    for surface in ["Hard", "Clay"]:
        players = list(surf_prof[surface].keys())[:3]
        print(f"\n{surface}:")
        for p in players:
            prof = surf_prof[surface][p]
            print(f"  {p} ({prof['match_count']} matches):")
            print(f"    Short (1-3): win={prof.get('short_win_rate', 0):.3f}, "
                  f"share={prof.get('short_pts_share', 0):.3f}")
            print(f"    Long (7+):   win={prof.get('long_win_rate', 0):.3f}, "
                  f"share={prof.get('long_pts_share', 0):.3f}")
