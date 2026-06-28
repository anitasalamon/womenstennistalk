"""Load and combine WTA match data from Jeff Sackmann CSV files."""

import glob
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


def load_matches(start_year=1985, end_year=2025, include_qual=False):
    """Load and combine WTA match CSVs for the given year range.

    Args:
        start_year: First year to include (default 1985 for reliable data).
        end_year: Last year to include.
        include_qual: Whether to include qualifying/ITF matches.

    Returns:
        DataFrame with all matches sorted by date.
    """
    frames = []
    for year in range(start_year, end_year + 1):
        path = DATA_DIR / f"wta_matches_{year}.csv"
        if path.exists():
            df = pd.read_csv(path, low_memory=False)
            frames.append(df)
        if include_qual:
            qual_path = DATA_DIR / f"wta_matches_qual_itf_{year}.csv"
            if qual_path.exists():
                df = pd.read_csv(qual_path, low_memory=False)
                frames.append(df)

    matches = pd.concat(frames, ignore_index=True)
    matches["tourney_date"] = pd.to_datetime(matches["tourney_date"], format="%Y%m%d")
    matches = matches.sort_values(["tourney_date", "match_num"]).reset_index(drop=True)
    return matches


def load_players():
    """Load the player master file."""
    path = DATA_DIR / "wta_players.csv"
    players = pd.read_csv(path)
    players["dob"] = pd.to_datetime(players["dob"], format="%Y%m%d", errors="coerce")
    return players


def load_rankings():
    """Load and combine all ranking files."""
    frames = []
    for path in sorted(DATA_DIR.glob("wta_rankings_*.csv")):
        df = pd.read_csv(path)
        frames.append(df)
    rankings = pd.concat(frames, ignore_index=True)
    rankings["ranking_date"] = pd.to_datetime(rankings["ranking_date"], format="%Y%m%d")
    return rankings.sort_values("ranking_date").reset_index(drop=True)
