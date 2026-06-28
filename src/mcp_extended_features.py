"""Extended MCP features: net points and return depth profiles.

Net point metrics (from NetPoints data):
    net_frequency   — net_pts / total_shots (how often they come to net)
    net_win_rate    — pts_won / net_pts (success when at net)
    pass_resilience — 1 - (passed_at_net / net_pts) (not getting passed)

Return depth metrics (from ReturnDepth data, Total rows):
    deep_return_pct   — (deep + very_deep) / returnable
    very_deep_pct     — very_deep / returnable
    return_error_rate — unforced / (returnable + unforced)

All metrics are averaged per-player (with surface-specific + overall fallback).
"""

import numpy as np
import pandas as pd
from pathlib import Path

MCP_DIR = Path(__file__).parent.parent / "data" / "mcp"
MIN_MATCHES = 3

# Feature column names for diffs
NET_DIFF_COLS = [
    "net_frequency_diff",
    "net_win_rate_diff",
    "net_pass_resilience_diff",
]

RETURN_DEPTH_DIFF_COLS = [
    "deep_return_pct_diff",
    "very_deep_pct_diff",
    "return_error_rate_diff",
]

ALL_EXTENDED_DIFF_COLS = NET_DIFF_COLS + RETURN_DEPTH_DIFF_COLS


def _filter_by_cutoff(df, cutoff_date):
    if cutoff_date is None:
        return df
    match_dates = df["match_id"].str[:8]
    return df[match_dates < cutoff_date].copy()


def _build_profiles(match_stats_df, surface_map):
    """Generic profile builder: group by (player, surface) and average metrics.

    Args:
        match_stats_df: DataFrame with columns [match_id, player, surface, ...metric_cols...]
        surface_map: dict match_id -> surface

    Returns:
        (surface_profiles, overall_profiles)
    """
    metric_cols = [c for c in match_stats_df.columns
                   if c not in ("match_id", "player", "surface")]

    surface_profiles = {}
    for surface in ["Hard", "Clay", "Grass"]:
        surf_data = match_stats_df[match_stats_df["surface"] == surface]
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

    overall_profiles = {}
    for player, grp in match_stats_df.groupby("player"):
        n = grp["match_id"].nunique()
        if n < MIN_MATCHES:
            continue
        profile = {"match_count": n}
        for col in metric_cols:
            vals = grp[col].dropna()
            profile[col] = vals.mean() if len(vals) > 0 else np.nan
        overall_profiles[player] = profile

    return surface_profiles, overall_profiles


def build_net_profiles(cutoff_date=None):
    """Build net play profiles from MCP NetPoints data."""
    net = pd.read_csv(MCP_DIR / "charting-w-stats-NetPoints.csv")
    net = _filter_by_cutoff(net, cutoff_date)
    # Use only the "NetPoints" row (aggregated net stats)
    net = net[net["row"] == "NetPoints"].copy()

    matches = pd.read_csv(MCP_DIR / "charting-w-matches.csv")
    matches = matches[matches["Surface"].isin(["Hard", "Clay", "Grass"])]
    surface_map = matches.set_index("match_id")["Surface"].to_dict()

    net = net[net["match_id"].isin(surface_map)].copy()
    net["surface"] = net["match_id"].map(surface_map)

    # Compute per-match metrics
    rows = []
    for _, r in net.iterrows():
        net_pts = r["net_pts"]
        total = r["total_shots"]
        if pd.isna(net_pts) or net_pts == 0 or pd.isna(total) or total == 0:
            continue
        rows.append({
            "match_id": r["match_id"],
            "player": r["player"],
            "surface": r["surface"],
            "net_frequency": net_pts / total,
            "net_win_rate": r["pts_won"] / net_pts if net_pts > 0 else np.nan,
            "net_pass_resilience": 1.0 - (r["passed_at_net"] / net_pts) if net_pts > 0 else np.nan,
        })

    stats_df = pd.DataFrame(rows)
    print(f"Net points data: {stats_df['match_id'].nunique()} matches, "
          f"{len(stats_df)} player-match rows")

    surf_prof, overall_prof = _build_profiles(stats_df, surface_map)
    for s in ["Hard", "Clay", "Grass"]:
        print(f"  {s}: {len(surf_prof.get(s, {}))} players")
    print(f"  Overall: {len(overall_prof)} players")

    return surf_prof, overall_prof


def build_return_depth_profiles(cutoff_date=None):
    """Build return depth profiles from MCP ReturnDepth data."""
    rd = pd.read_csv(MCP_DIR / "charting-w-stats-ReturnDepth.csv")
    rd = _filter_by_cutoff(rd, cutoff_date)
    # Use only "Total" rows
    rd = rd[rd["row"] == "Total"].copy()

    matches = pd.read_csv(MCP_DIR / "charting-w-matches.csv")
    matches = matches[matches["Surface"].isin(["Hard", "Clay", "Grass"])]
    surface_map = matches.set_index("match_id")["Surface"].to_dict()

    rd = rd[rd["match_id"].isin(surface_map)].copy()
    rd["surface"] = rd["match_id"].map(surface_map)

    rows = []
    for _, r in rd.iterrows():
        returnable = r["returnable"]
        if pd.isna(returnable) or returnable == 0:
            continue
        deep = r.get("deep", 0) or 0
        very_deep = r.get("very_deep", 0) or 0
        unforced = r.get("unforced", 0) or 0

        rows.append({
            "match_id": r["match_id"],
            "player": r["player"],
            "surface": r["surface"],
            "deep_return_pct": (deep + very_deep) / returnable,
            "very_deep_pct": very_deep / returnable,
            "return_error_rate": unforced / (returnable + unforced) if (returnable + unforced) > 0 else np.nan,
        })

    stats_df = pd.DataFrame(rows)
    print(f"Return depth data: {stats_df['match_id'].nunique()} matches, "
          f"{len(stats_df)} player-match rows")

    surf_prof, overall_prof = _build_profiles(stats_df, surface_map)
    for s in ["Hard", "Clay", "Grass"]:
        print(f"  {s}: {len(surf_prof.get(s, {}))} players")
    print(f"  Overall: {len(overall_prof)} players")

    return surf_prof, overall_prof


def _lookup(player, surface, surface_profiles, overall_profiles):
    prof = surface_profiles.get(surface, {}).get(player)
    if prof is not None:
        return prof
    return overall_profiles.get(player)


def add_extended_mcp_features(feature_matrix, matches,
                               net_surf, net_overall,
                               rd_surf, rd_overall):
    """Add net point + return depth diff features to the feature matrix."""
    rng = np.random.RandomState(42)
    swap = rng.randint(0, 2, size=len(matches)).astype(bool)

    winner_names = matches["winner_name"].values
    loser_names = matches["loser_name"].values
    surfaces = matches["surface"].values

    p1_names = np.where(swap, loser_names, winner_names)
    p2_names = np.where(swap, winner_names, loser_names)

    net_metrics = ["net_frequency", "net_win_rate", "net_pass_resilience"]
    rd_metrics = ["deep_return_pct", "very_deep_pct", "return_error_rate"]

    # Pre-allocate
    net_diffs = {m: np.full(len(matches), np.nan) for m in net_metrics}
    rd_diffs = {m: np.full(len(matches), np.nan) for m in rd_metrics}

    coverage = {"both": 0, "missing": 0}

    for i in range(len(matches)):
        surf = surfaces[i]
        if pd.isna(surf):
            surf = "Hard"

        # Net profiles
        p1_net = _lookup(p1_names[i], surf, net_surf, net_overall)
        p2_net = _lookup(p2_names[i], surf, net_surf, net_overall)
        if p1_net and p2_net:
            for m in net_metrics:
                net_diffs[m][i] = p1_net.get(m, np.nan) - p2_net.get(m, np.nan)

        # Return depth profiles
        p1_rd = _lookup(p1_names[i], surf, rd_surf, rd_overall)
        p2_rd = _lookup(p2_names[i], surf, rd_surf, rd_overall)
        if p1_rd and p2_rd:
            for m in rd_metrics:
                rd_diffs[m][i] = p1_rd.get(m, np.nan) - p2_rd.get(m, np.nan)

        if (p1_net and p2_net) or (p1_rd and p2_rd):
            coverage["both"] += 1
        else:
            coverage["missing"] += 1

    fm = feature_matrix.copy()

    # Add net diff columns
    for m, col_name in zip(net_metrics, NET_DIFF_COLS):
        fm[col_name] = net_diffs[m]

    # Add return depth diff columns
    for m, col_name in zip(rd_metrics, RETURN_DEPTH_DIFF_COLS):
        fm[col_name] = rd_diffs[m]

    total = len(matches)
    both = coverage["both"]
    print(f"\nExtended MCP coverage:")
    print(f"  At least one feature set available: {both}/{total} ({both/total*100:.1f}%)")

    return fm


if __name__ == "__main__":
    print("Building net profiles...")
    ns, no = build_net_profiles()
    print("\nBuilding return depth profiles...")
    rs, ro = build_return_depth_profiles()
