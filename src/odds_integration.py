"""Integrate betting odds from tennis-data.co.uk into the feature matrix.

Matches tennis-data.co.uk rows (Winner/Loser in "Last I." format) to the
Sackmann-based feature matrix using the existing name lookup infrastructure.

Adds implied probability features:
  - p1_implied_prob_b365, p2_implied_prob_b365, implied_prob_diff_b365
  - p1_implied_prob_avg,  p2_implied_prob_avg,  implied_prob_diff_avg
"""

import sys
import os
import warnings

sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/anita/Documents/Tennis/src")
sys.path.insert(0, "/home/anita/Documents/Tennis/scripts")

import numpy as np
import pandas as pd
from pathlib import Path

from convert_tennis_data_co_uk_to_sackmann import (
    _build_player_lookup,
    _lookup_player,
)

DATA_DIR = Path("/home/anita/Documents/Tennis/data")
CACHE_DIR = DATA_DIR / "cache"
ODDS_PATH = DATA_DIR / "odds" / "wta_2020_2026_combined.csv"

ODDS_FEATURE_COLS = [
    "p1_implied_prob_b365",
    "p2_implied_prob_b365",
    "implied_prob_diff_b365",
    "p1_implied_prob_avg",
    "p2_implied_prob_avg",
    "implied_prob_diff_avg",
]


def compute_implied_probs(odds_w, odds_l):
    """Convert decimal odds to normalized implied probabilities.

    Returns (prob_winner, prob_loser) after removing the overround.
    """
    try:
        odds_w = float(odds_w)
        odds_l = float(odds_l)
    except (ValueError, TypeError):
        return np.nan, np.nan
    if pd.isna(odds_w) or pd.isna(odds_l) or odds_w <= 1 or odds_l <= 1:
        return np.nan, np.nan
    raw_w = 1.0 / odds_w
    raw_l = 1.0 / odds_l
    margin = raw_w + raw_l
    return raw_w / margin, raw_l / margin


def build_name_mapping(odds_df, data_dir):
    """Map tennis-data.co.uk names to Sackmann names.

    Returns dict: td_name -> sackmann_full_name
    """
    player_lookup = _build_player_lookup(data_dir)

    # Get unique names from odds data
    td_names = set(odds_df["Winner"].dropna().unique()) | set(
        odds_df["Loser"].dropna().unique()
    )

    mapping = {}
    matched = 0
    unmatched_names = []

    for td_name in td_names:
        info = _lookup_player(td_name.strip(), player_lookup)
        if info:
            mapping[td_name.strip()] = info[0]  # full name
            matched += 1
        else:
            unmatched_names.append(td_name.strip())

    print(f"Name mapping: {matched}/{len(td_names)} names matched "
          f"({matched/len(td_names)*100:.1f}%)")
    if unmatched_names:
        print(f"  Unmatched ({len(unmatched_names)}): {unmatched_names[:15]}...")

    return mapping


def match_odds_to_features(odds_df, fm, matches_slim, name_mapping):
    """Match odds rows to feature matrix rows and add implied probability features.

    Matching strategy: (winner_name, loser_name) + date window.
    The feature matrix has randomized p1/p2 via the swap in build_feature_matrix(),
    but matches_slim stores the original (winner, loser) order. The target column
    tells us the assignment: target=1 means p1=winner, target=0 means p1=loser.
    """
    # Map td names to sackmann names in odds data
    odds = odds_df.copy()
    odds["Date"] = pd.to_datetime(odds["Date"], format="mixed", dayfirst=True)
    odds["sack_winner"] = odds["Winner"].str.strip().map(name_mapping)
    odds["sack_loser"] = odds["Loser"].str.strip().map(name_mapping)

    # Drop rows where name mapping failed
    valid_odds = odds.dropna(subset=["sack_winner", "sack_loser"]).copy()
    print(f"\nOdds rows with valid name mapping: {len(valid_odds)}/{len(odds)}")

    # Compute implied probs for each odds source
    for prefix, w_col, l_col in [
        ("b365", "B365W", "B365L"),
        ("avg", "AvgW", "AvgL"),
    ]:
        w_probs = []
        l_probs = []
        for _, row in valid_odds.iterrows():
            pw, pl = compute_implied_probs(row[w_col], row[l_col])
            w_probs.append(pw)
            l_probs.append(pl)
        valid_odds[f"implied_w_{prefix}"] = w_probs
        valid_odds[f"implied_l_{prefix}"] = l_probs

    # Build odds lookup: (winner_name, loser_name, match_date) -> odds row
    odds_lookup = {}
    for idx, row in valid_odds.iterrows():
        key = (row["sack_winner"], row["sack_loser"])
        if key not in odds_lookup:
            odds_lookup[key] = []
        odds_lookup[key].append(row)

    # Now match to feature matrix
    # matches_slim has winner_name, loser_name, surface, tourney_date (aligned to fm)
    fm_out = fm.copy()

    for col in ODDS_FEATURE_COLS:
        fm_out[col] = np.nan

    matched = 0
    multi_match = 0

    for i in range(len(fm)):
        w_name = matches_slim.iloc[i]["winner_name"]
        l_name = matches_slim.iloc[i]["loser_name"]
        fm_date = pd.Timestamp(fm.iloc[i]["tourney_date"])

        key = (w_name, l_name)
        candidates = odds_lookup.get(key, [])

        if not candidates:
            continue

        # Find closest date match within window
        # td.co.uk Date is the actual match date; Sackmann tourney_date is
        # tournament start. Match date is typically tourney_date to tourney_date+13.
        best_row = None
        best_gap = float("inf")

        for orow in candidates:
            gap = abs((orow["Date"] - fm_date).days)
            # Match date should be >= tourney start, and within 14 days
            if gap < best_gap and gap <= 14:
                best_gap = gap
                best_row = orow

        if best_row is None:
            continue

        matched += 1
        if len(candidates) > 1:
            multi_match += 1

        # Assign to p1/p2 based on target (swap)
        target = fm.iloc[i]["target"]

        for prefix in ["b365", "avg"]:
            imp_w = best_row[f"implied_w_{prefix}"]
            imp_l = best_row[f"implied_l_{prefix}"]

            if target == 1:  # p1 is winner
                p1_prob, p2_prob = imp_w, imp_l
            else:  # p1 is loser
                p1_prob, p2_prob = imp_l, imp_w

            fm_out.at[fm_out.index[i], f"p1_implied_prob_{prefix}"] = p1_prob
            fm_out.at[fm_out.index[i], f"p2_implied_prob_{prefix}"] = p2_prob
            fm_out.at[fm_out.index[i], f"implied_prob_diff_{prefix}"] = (
                p1_prob - p2_prob
            )

    print(f"\nMatched {matched:,}/{len(fm):,} feature matrix rows to odds "
          f"({matched/len(fm)*100:.1f}%)")

    # Coverage by year
    fm_out["_year"] = pd.to_datetime(fm_out["tourney_date"]).dt.year
    for year in sorted(fm_out["_year"].unique()):
        year_mask = fm_out["_year"] == year
        year_total = year_mask.sum()
        year_has_odds = fm_out.loc[year_mask, "implied_prob_diff_b365"].notna().sum()
        if year_has_odds > 0:
            print(f"  {year}: {year_has_odds}/{year_total} "
                  f"({year_has_odds/year_total*100:.1f}%)")
    fm_out.drop(columns=["_year"], inplace=True)

    if multi_match > 0:
        print(f"  (of which {multi_match} had multiple candidates, picked closest date)")

    return fm_out


def main():
    print("=" * 72)
    print("BETTING ODDS INTEGRATION")
    print("=" * 72)

    # Load data
    print("\nLoading odds data...")
    odds_df = pd.read_csv(ODDS_PATH)
    print(f"  {len(odds_df)} odds rows, years: "
          f"{pd.to_datetime(odds_df['Date'], format='mixed', dayfirst=True).dt.year.unique()}")

    print("\nLoading feature matrix and matches_slim...")
    fm = pd.read_csv(f"{CACHE_DIR}/feature_matrix.csv")
    fm["tourney_date"] = pd.to_datetime(fm["tourney_date"])
    matches_slim = pd.read_csv(f"{CACHE_DIR}/matches_slim.csv")
    matches_slim["tourney_date"] = pd.to_datetime(matches_slim["tourney_date"])
    print(f"  Feature matrix: {fm.shape}")
    print(f"  Matches slim: {matches_slim.shape}")

    # Build name mapping
    print("\nBuilding name mapping (tennis-data.co.uk -> Sackmann)...")
    name_mapping = build_name_mapping(odds_df, DATA_DIR)

    # Save mapping for audit
    mapping_df = pd.DataFrame(
        [(k, v) for k, v in sorted(name_mapping.items())],
        columns=["td_name", "sackmann_name"],
    )
    mapping_df.to_csv(CACHE_DIR / "odds_name_mapping.csv", index=False)
    print(f"  Saved mapping to {CACHE_DIR / 'odds_name_mapping.csv'}")

    # Match and integrate
    print("\nMatching odds to feature matrix...")
    fm_with_odds = match_odds_to_features(odds_df, fm, matches_slim, name_mapping)

    # Summary stats for the odds features
    has_b365 = fm_with_odds["implied_prob_diff_b365"].notna()
    print(f"\nOdds coverage summary:")
    print(f"  Total rows with B365 odds: {has_b365.sum():,}/{len(fm_with_odds):,}")

    # Check 2024 holdout specifically (our test set)
    test_mask = fm_with_odds["tourney_date"] >= pd.Timestamp("2024-01-01")
    test_odds = fm_with_odds.loc[test_mask, "implied_prob_diff_b365"].notna().sum()
    print(f"  2024 holdout with B365 odds: {test_odds}/{test_mask.sum()}")

    if has_b365.sum() > 0:
        print(f"\n  B365 implied prob diff stats (where available):")
        print(f"    mean: {fm_with_odds.loc[has_b365, 'implied_prob_diff_b365'].mean():.4f}")
        print(f"    std:  {fm_with_odds.loc[has_b365, 'implied_prob_diff_b365'].std():.4f}")

    # Save augmented feature matrix
    out_path = CACHE_DIR / "feature_matrix_with_odds.csv"
    fm_with_odds.to_csv(out_path, index=False)
    print(f"\nSaved augmented feature matrix to {out_path}")
    print(f"  Shape: {fm_with_odds.shape} (was {fm.shape})")
    print("DONE.")


if __name__ == "__main__":
    main()
