"""Surface-specific MCP style profiles for WTA match prediction.

A player's style can differ dramatically between surfaces. Averaging clay
and hard court stats washes out signal. This module computes separate
profiles per surface and uses the one matching the current match's surface,
falling back to the overall profile when surface-specific data is sparse.

Style metrics (from Overview data):
    winner_rate      — winners / (winners + unforced)
    fh_winner_pct    — forehand winners / total winners
    ue_rate          — unforced errors / total points (serve_pts + return_pts)
    fh_ue_pct        — forehand UEs / total UEs
"""

import numpy as np
import pandas as pd
from pathlib import Path

MCP_DIR = Path(__file__).parent.parent / "data" / "mcp"

# Minimum charted matches on a surface to use the surface-specific profile
MIN_SURFACE_MATCHES = 3

# The four style metrics we compute
SURFACE_STYLE_METRICS = [
    "winner_rate",
    "fh_winner_pct",
    "ue_rate",
    "fh_ue_pct",
]

# Feature column names for the model (diffs only — learned from prior experiments)
SURFACE_MCP_DIFF_COLS = [f"surf_mcp_{m}_diff" for m in SURFACE_STYLE_METRICS]


def _safe_div(num, den):
    """Safe division returning NaN when denominator is 0 or either value is NaN."""
    if pd.isna(num) or pd.isna(den) or den == 0:
        return np.nan
    return num / den


def _filter_by_cutoff(df, cutoff_date):
    """Filter DataFrame to only include matches before cutoff_date.

    Args:
        df: DataFrame with a 'match_id' column where the first 8 chars are YYYYMMDD.
        cutoff_date: String like "20240101". If None, no filtering is applied.
    """
    if cutoff_date is None:
        return df
    match_dates = df["match_id"].str[:8]
    return df[match_dates < cutoff_date].copy()


def _compute_match_style(row):
    """Compute per-match style metrics from an Overview Total row.

    Returns a dict of style metric values for this single match performance.
    """
    winners = row.get("winners", 0)
    winners_fh = row.get("winners_fh", 0)
    unforced = row.get("unforced", 0)
    unforced_fh = row.get("unforced_fh", 0)
    serve_pts = row.get("serve_pts", np.nan)
    return_pts = row.get("return_pts", np.nan)

    # Total points played by this player
    total_pts = np.nan
    if not pd.isna(serve_pts) and not pd.isna(return_pts):
        total_pts = serve_pts + return_pts

    return {
        "winner_rate": _safe_div(winners, winners + unforced),
        "fh_winner_pct": _safe_div(winners_fh, winners),
        "ue_rate": _safe_div(unforced, total_pts),
        "fh_ue_pct": _safe_div(unforced_fh, unforced),
    }


def build_surface_profiles(cutoff_date=None):
    """Build per-player, per-surface style profiles from MCP Overview data.

    Joins Overview stats with the matches file (which has Surface column).
    Only matches present in the matches file have surface labels and detailed
    serve/return stats.

    Args:
        cutoff_date: If provided (string like "20240101"), only include MCP
                     matches before this date to prevent data leakage.

    Returns:
        (surface_profiles, overall_profiles) where:
        - surface_profiles: dict[surface][player] -> dict of averaged style metrics
        - overall_profiles: dict[player] -> dict of averaged style metrics (fallback)
    """
    # Load Overview (Total rows only) and matches file
    overview = pd.read_csv(MCP_DIR / "charting-w-stats-Overview.csv")
    overview = _filter_by_cutoff(overview, cutoff_date)
    totals = overview[overview["set"] == "Total"].copy()

    mcp_matches = pd.read_csv(MCP_DIR / "charting-w-matches.csv")
    # Keep only valid surface labels
    mcp_matches = mcp_matches[mcp_matches["Surface"].isin(["Hard", "Clay", "Grass"])]
    surface_map = mcp_matches.set_index("match_id")["Surface"].to_dict()

    # Filter totals to only matches with surface info (and serve/return stats)
    totals = totals[totals["match_id"].isin(surface_map)].copy()
    totals["surface"] = totals["match_id"].map(surface_map)

    print(f"Surface MCP data: {totals['match_id'].nunique()} matches "
          f"({len(totals)} player-match rows)")
    print(f"  Surface breakdown: "
          f"{dict(totals.groupby('surface')['match_id'].nunique())}")

    # Compute per-match style metrics for every player-match row
    match_styles = []
    for _, row in totals.iterrows():
        style = _compute_match_style(row)
        style["player"] = row["player"]
        style["surface"] = row["surface"]
        style["match_id"] = row["match_id"]
        match_styles.append(style)

    styles_df = pd.DataFrame(match_styles)

    # --- Build surface-specific profiles ---
    surface_profiles = {}  # surface -> player -> {metric: value, match_count: n}
    for surface in ["Hard", "Clay", "Grass"]:
        surf_data = styles_df[styles_df["surface"] == surface]
        surface_profiles[surface] = {}
        for player, grp in surf_data.groupby("player"):
            n = grp["match_id"].nunique()
            if n < MIN_SURFACE_MATCHES:
                continue
            profile = {"match_count": n}
            for metric in SURFACE_STYLE_METRICS:
                vals = grp[metric].dropna()
                profile[metric] = vals.mean() if len(vals) > 0 else np.nan
            surface_profiles[surface][player] = profile

        print(f"  {surface}: {len(surface_profiles[surface])} players "
              f"(>= {MIN_SURFACE_MATCHES} matches)")

    # --- Build overall profiles (fallback) ---
    overall_profiles = {}
    for player, grp in styles_df.groupby("player"):
        n = grp["match_id"].nunique()
        if n < MIN_SURFACE_MATCHES:
            continue
        profile = {"match_count": n}
        for metric in SURFACE_STYLE_METRICS:
            vals = grp[metric].dropna()
            profile[metric] = vals.mean() if len(vals) > 0 else np.nan
        overall_profiles[player] = profile

    print(f"  Overall fallback: {len(overall_profiles)} players")

    return surface_profiles, overall_profiles


def _lookup_profile(player, surface, surface_profiles, overall_profiles):
    """Look up a player's style profile for a given surface.

    Priority: surface-specific profile > overall profile > None.

    Returns:
        dict of style metrics, or None if player has no MCP data at all.
    """
    # Try surface-specific first
    surf_prof = surface_profiles.get(surface, {}).get(player)
    if surf_prof is not None:
        return surf_prof, "surface"

    # Fall back to overall
    overall_prof = overall_profiles.get(player)
    if overall_prof is not None:
        return overall_prof, "overall"

    return None, "missing"


def add_surface_mcp_features(feature_matrix, matches, surface_profiles,
                              overall_profiles):
    """Add surface-specific MCP diff features to a feature matrix.

    For each match, looks up the match surface and retrieves the
    surface-specific profile for each player. Falls back to overall
    profile when surface-specific data is unavailable.

    Only diff features are added (p1 - p2), as learned from prior
    experiments that diffs work better than raw + diff.

    Args:
        feature_matrix: DataFrame from build_feature_matrix().
        matches: Original matches DataFrame (needs winner_name, loser_name, surface).
        surface_profiles: From build_surface_profiles().
        overall_profiles: From build_surface_profiles().

    Returns:
        feature_matrix with surface MCP diff columns added.
    """
    # Reconstruct the same random swap used in build_feature_matrix
    rng = np.random.RandomState(42)
    swap = rng.randint(0, 2, size=len(matches)).astype(bool)

    winner_names = matches["winner_name"].values
    loser_names = matches["loser_name"].values
    surfaces = matches["surface"].values

    p1_names = np.where(swap, loser_names, winner_names)
    p2_names = np.where(swap, winner_names, loser_names)

    # Track coverage stats
    coverage = {"surface": 0, "overall": 0, "missing": 0}

    # Pre-allocate diff arrays
    diff_arrays = {m: np.full(len(matches), np.nan) for m in SURFACE_STYLE_METRICS}

    for i in range(len(matches)):
        p1_name = p1_names[i]
        p2_name = p2_names[i]
        surf = surfaces[i]
        if pd.isna(surf):
            surf = "Hard"  # default fallback

        p1_prof, p1_src = _lookup_profile(p1_name, surf, surface_profiles,
                                           overall_profiles)
        p2_prof, p2_src = _lookup_profile(p2_name, surf, surface_profiles,
                                           overall_profiles)

        # Track coverage (at least one player must have data for the diff)
        if p1_prof is not None and p2_prof is not None:
            # Best source of the two
            if p1_src == "surface" or p2_src == "surface":
                coverage["surface"] += 1
            else:
                coverage["overall"] += 1
        else:
            coverage["missing"] += 1

        for metric in SURFACE_STYLE_METRICS:
            p1_val = p1_prof[metric] if p1_prof is not None else np.nan
            p2_val = p2_prof[metric] if p2_prof is not None else np.nan
            diff_arrays[metric][i] = p1_val - p2_val

    # Add diff columns to feature matrix
    fm = feature_matrix.copy()
    for metric in SURFACE_STYLE_METRICS:
        col_name = f"surf_mcp_{metric}_diff"
        fm[col_name] = diff_arrays[metric]

    # Report coverage
    total = len(matches)
    print(f"\nSurface MCP feature coverage:")
    print(f"  Both players have data: {coverage['surface'] + coverage['overall']} / "
          f"{total} ({(coverage['surface'] + coverage['overall']) / total * 100:.1f}%)")
    print(f"    - Surface-specific: {coverage['surface']} "
          f"({coverage['surface'] / total * 100:.1f}%)")
    print(f"    - Overall fallback: {coverage['overall']} "
          f"({coverage['overall'] / total * 100:.1f}%)")
    print(f"  Missing (>= 1 player no data): {coverage['missing']} "
          f"({coverage['missing'] / total * 100:.1f}%)")

    return fm


def get_surface_coverage_breakdown(feature_matrix, matches,
                                    surface_profiles, overall_profiles):
    """Get per-surface coverage statistics.

    Returns a dict: surface -> {total, surface_specific, overall, missing, pct}.
    """
    rng = np.random.RandomState(42)
    swap = rng.randint(0, 2, size=len(matches)).astype(bool)

    winner_names = matches["winner_name"].values
    loser_names = matches["loser_name"].values
    surfaces = matches["surface"].values

    p1_names = np.where(swap, loser_names, winner_names)
    p2_names = np.where(swap, winner_names, loser_names)

    breakdown = {}
    for surf in ["Hard", "Clay", "Grass"]:
        mask = surfaces == surf
        n_total = mask.sum()
        n_surface = 0
        n_overall = 0
        n_missing = 0

        for i in np.where(mask)[0]:
            p1_prof, p1_src = _lookup_profile(p1_names[i], surf,
                                               surface_profiles, overall_profiles)
            p2_prof, p2_src = _lookup_profile(p2_names[i], surf,
                                               surface_profiles, overall_profiles)
            if p1_prof is not None and p2_prof is not None:
                if p1_src == "surface" or p2_src == "surface":
                    n_surface += 1
                else:
                    n_overall += 1
            else:
                n_missing += 1

        both = n_surface + n_overall
        breakdown[surf] = {
            "total": n_total,
            "surface_specific": n_surface,
            "overall_fallback": n_overall,
            "missing": n_missing,
            "coverage_pct": both / n_total * 100 if n_total > 0 else 0,
        }

    return breakdown


if __name__ == "__main__":
    # Quick test: build profiles and show summary
    surf_prof, overall_prof = build_surface_profiles()
    print("\n--- Sample profiles ---")
    for surface in ["Hard", "Clay", "Grass"]:
        players = list(surf_prof[surface].keys())[:3]
        print(f"\n{surface}:")
        for p in players:
            prof = surf_prof[surface][p]
            print(f"  {p} ({prof['match_count']} matches): "
                  f"winner_rate={prof['winner_rate']:.3f}, "
                  f"ue_rate={prof['ue_rate']:.3f}")
