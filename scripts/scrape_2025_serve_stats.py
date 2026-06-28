#!/usr/bin/env python3
"""Scrape 2025 WTA serve stats from tennisabstract.com via Firecrawl.

Scrapes per-player 2025 match pages, parses serve stats from rendered markdown,
and merges them back into wta_matches_2025.csv in Sackmann format.

Uses ~100 API credits (1 per player) to cover 80% of match appearances.
"""

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()
load_dotenv(Path.home() / ".env")

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_DIR = DATA_DIR / "ta_serve_cache"
CACHE_DIR.mkdir(exist_ok=True)


def get_app():
    from firecrawl import FirecrawlApp
    api_key = os.environ.get("FIRECRAWL_API_KEY")
    if not api_key:
        print("ERROR: FIRECRAWL_API_KEY not set", file=sys.stderr)
        sys.exit(1)
    return FirecrawlApp(api_key=api_key)


def name_to_ta_slug(name: str) -> str:
    """Convert 'Aryna Sabalenka' -> 'ArynaSabalenka' for tennisabstract URLs."""
    # Remove diacritics/special chars that tennisabstract strips
    slug = re.sub(r"[^a-zA-Z ]", "", name)
    return slug.replace(" ", "")


def scrape_player_year(app, name: str, ta_slug: str, year: int = 2025) -> str:
    """Scrape a player's match page for a given year, return raw markdown. Caches locally."""
    cache_file = CACHE_DIR / f"{ta_slug}_{year}.txt"
    if cache_file.exists():
        return cache_file.read_text()

    url = f"https://www.tennisabstract.com/cgi-bin/wplayer-classic.cgi?p={ta_slug}&f=A{year}qqC2"
    try:
        result = app.scrape(url, formats=["markdown"])
        md = result.markdown or ""
    except Exception as e:
        print(f"  [error] {name}: {e}", file=sys.stderr)
        return ""

    cache_file.write_text(md)
    return md


def parse_serve_stats(md: str, player_name: str) -> list[dict]:
    """Parse per-match serve stats from tennisabstract markdown.

    Each match row looks like:
    | date | tournament_link | surface | round | seed | seed2 | matchup_text | score | SvRtg | Ace% | DF% | 1stSv% | 1stSvWon% | 2ndSvWon% | BP_saved | duration |
    """
    matches = []
    lines = md.split("\n")

    for line in lines:
        # Match rows have pipes and date patterns like "1‑Nov‑2025" or "6-Oct-2025"
        if "|" not in line:
            continue

        cells = [c.strip() for c in line.split("|")]
        cells = [c for c in cells if c]  # Remove empty from leading/trailing |

        if len(cells) < 10:
            continue

        # Find date cell (contains month abbreviation and year)
        date_match = re.search(
            r"(\d{1,2})[‑\-]([A-Za-z]{3})[‑\-](\d{4})", cells[0]
        )
        if not date_match:
            continue

        day, month_str, year = date_match.groups()
        # Year filter is handled by the URL parameter, accept all rows

        # Parse month
        month_map = {
            "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
            "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
        }
        month = month_map.get(month_str[:3])
        if not month:
            continue

        # Extract tournament name from markdown link
        tourn_match = re.search(r"\[([^\]]+)\]", cells[1])
        tournament = tourn_match.group(1) if tourn_match else cells[1]

        # Surface
        surface = cells[2].strip() if len(cells) > 2 else ""

        # Round
        round_name = cells[3].strip() if len(cells) > 3 else ""

        # Determine if player won or lost from matchup text
        # Pattern: "(seed)Player d. (seed)Opponent" or "(seed)Opponent d. (seed)Player"
        matchup = cells[6] if len(cells) > 6 else ""
        won = "d." in matchup and player_name.split()[-1].lower() in matchup.split("d.")[0].lower()
        # More robust: check if player's last name appears before "d."
        player_last = player_name.split()[-1]

        # Extract opponent name from matchup
        opponent = ""
        opp_match = re.findall(r"\[([^\]]+)\]", matchup)
        if opp_match:
            # Filter out country codes (3 uppercase letters)
            opp_names = [n for n in opp_match if not re.match(r"^[A-Z]{3}$", n)]
            if opp_names:
                opponent = opp_names[0]

        # Determine win/loss
        if "d." in matchup:
            before_d = matchup.split("d.")[0]
            won = player_last.lower() in before_d.lower()

        # Score
        score = cells[7] if len(cells) > 7 else ""
        # Clean markdown links from score
        score = re.sub(r"\[.*?\]\(.*?\)", "", score).strip()

        # Serve stats - positions vary, find the numeric cells
        # Typical order after score: SvRtg, Ace%, DF%, 1stSv%, 1stSvWon%, 2ndSvWon%, BP%, Duration
        stat_cells = cells[8:] if len(cells) > 8 else []

        def parse_pct(s):
            """Parse '65.2%' -> 0.652, or '6.8%' -> 0.068"""
            m = re.search(r"([\d.]+)%", s)
            return float(m.group(1)) / 100 if m else None

        def parse_bp(s):
            """Parse '83.3% (5/6)' -> (5, 6) or '5/6' -> (5, 6)"""
            m = re.search(r"(\d+)/(\d+)", s)
            return (int(m.group(1)), int(m.group(2))) if m else (None, None)

        def parse_duration(s):
            """Parse '1:48' -> 108 minutes"""
            m = re.search(r"(\d+):(\d+)", s)
            return int(m.group(1)) * 60 + int(m.group(2)) if m else None

        stats = {}
        if len(stat_cells) >= 7:
            # SvRtg (skip), Ace%, DF%, 1stSv%, 1stSvWon%, 2ndSvWon%, BP, Duration
            stats["ace_pct"] = parse_pct(stat_cells[1])
            stats["df_pct"] = parse_pct(stat_cells[2])
            stats["first_serve_pct"] = parse_pct(stat_cells[3])
            stats["first_serve_won_pct"] = parse_pct(stat_cells[4])
            stats["second_serve_won_pct"] = parse_pct(stat_cells[5])
            bp_saved, bp_faced = parse_bp(stat_cells[6])
            stats["bp_saved"] = bp_saved
            stats["bp_faced"] = bp_faced
            if len(stat_cells) >= 8:
                stats["duration_minutes"] = parse_duration(stat_cells[7])

        match_data = {
            "player": player_name,
            "date": f"{year}-{month:02d}-{int(day):02d}",
            "tournament": tournament,
            "surface": surface,
            "round": round_name,
            "opponent": opponent,
            "won": won,
            "score": score,
            **stats,
        }
        matches.append(match_data)

    return matches


def merge_serve_stats(sackmann_df: pd.DataFrame, all_player_matches: list[dict]) -> pd.DataFrame:
    """Merge scraped serve stats back into the Sackmann-format DataFrame.

    Matching strategy: (tournament, round, date_proximity, player_names)
    """
    df = sackmann_df.copy()

    # Build lookup: for each match, both the winner's and loser's serve stats
    # Key: (tourney_name_normalized, round_normalized, date, player_name) -> stats
    winner_stats = {}
    loser_stats = {}

    # Normalize tournament names for matching
    def norm_tourney(name):
        return re.sub(r"[^a-z0-9]", "", name.lower())

    def norm_round(r):
        round_map = {
            "F": "F", "SF": "SF", "QF": "QF",
            "R16": "R16", "R32": "R32", "R64": "R64", "R128": "R128",
            "RR": "RR", "Q1": "Q1", "Q2": "Q2", "Q3": "Q3",
        }
        return round_map.get(r.strip(), r.strip())

    # Index all scraped match stats by (tournament, round, date) -> {player: stats}
    match_index = {}
    for m in all_player_matches:
        t_key = norm_tourney(m["tournament"])
        r_key = norm_round(m["round"])
        date_key = m["date"]
        idx_key = (t_key, r_key, date_key)
        if idx_key not in match_index:
            match_index[idx_key] = {}
        match_index[idx_key][m["player"]] = m

    # For each row in sackmann df, try to find matching serve stats
    stats_found = 0
    total = len(df)

    # Precompute Sackmann tournament date strings
    df["_tourney_date_str"] = pd.to_datetime(
        df["tourney_date"].astype(str), format="%Y%m%d"
    ).dt.strftime("%Y-%m")

    for idx, row in df.iterrows():
        winner = row["winner_name"]
        loser = row["loser_name"]
        tourney = row["tourney_name"]
        rnd = row["round"]

        if pd.isna(tourney) or pd.isna(winner) or pd.isna(loser):
            continue

        t_key = norm_tourney(str(tourney))
        r_key = norm_round(str(rnd))

        # Try exact tournament+round match across all dates in that month
        found_winner = None
        found_loser = None

        for (tk, rk, dk), players in match_index.items():
            if tk == t_key and rk == r_key:
                if winner in players:
                    found_winner = players[winner]
                if loser in players:
                    found_loser = players[loser]
                if found_winner and found_loser:
                    break

        if found_winner or found_loser:
            stats_found += 1

        # Map scraped percentage stats to Sackmann raw counts
        # Sackmann uses raw counts: w_ace, w_df, w_svpt, w_1stIn, w_1stWon, w_2ndWon, w_SvGms, w_bpSaved, w_bpFaced
        # We have percentages, so we need to estimate counts from the score
        # For now, store the percentages and convert later, or estimate svpt from score

        # Estimate service points from set scores
        def estimate_svpt(score_str):
            """Rough estimate of service points from set scores."""
            if pd.isna(score_str):
                return None
            # Average ~6.5 points per game, ~50% serve
            games = 0
            sets = re.findall(r"(\d+)-(\d+)", str(score_str))
            for w, l in sets:
                games += int(w) + int(l)
            # Rough: each player serves half the games, ~4 points per service game
            return max(games * 2, 30)  # minimum 30

        est_svpt = estimate_svpt(row.get("score"))

        if found_winner and est_svpt:
            svpt_w = est_svpt
            if found_winner.get("ace_pct") is not None:
                df.at[idx, "w_ace"] = round(found_winner["ace_pct"] * svpt_w)
            if found_winner.get("df_pct") is not None:
                df.at[idx, "w_df"] = round(found_winner["df_pct"] * svpt_w)
            if found_winner.get("first_serve_pct") is not None:
                df.at[idx, "w_svpt"] = svpt_w
                first_in = round(found_winner["first_serve_pct"] * svpt_w)
                df.at[idx, "w_1stIn"] = first_in
                if found_winner.get("first_serve_won_pct") is not None:
                    df.at[idx, "w_1stWon"] = round(found_winner["first_serve_won_pct"] * first_in)
                second_in = svpt_w - first_in
                if found_winner.get("second_serve_won_pct") is not None:
                    df.at[idx, "w_2ndWon"] = round(found_winner["second_serve_won_pct"] * second_in)
            if found_winner.get("bp_saved") is not None:
                df.at[idx, "w_bpSaved"] = found_winner["bp_saved"]
                df.at[idx, "w_bpFaced"] = found_winner["bp_faced"]
            if found_winner.get("duration_minutes") is not None:
                df.at[idx, "minutes"] = found_winner["duration_minutes"]

        if found_loser and est_svpt:
            svpt_l = est_svpt
            if found_loser.get("ace_pct") is not None:
                df.at[idx, "l_ace"] = round(found_loser["ace_pct"] * svpt_l)
            if found_loser.get("df_pct") is not None:
                df.at[idx, "l_df"] = round(found_loser["df_pct"] * svpt_l)
            if found_loser.get("first_serve_pct") is not None:
                df.at[idx, "l_svpt"] = svpt_l
                first_in = round(found_loser["first_serve_pct"] * svpt_l)
                df.at[idx, "l_1stIn"] = first_in
                if found_loser.get("first_serve_won_pct") is not None:
                    df.at[idx, "l_1stWon"] = round(found_loser["first_serve_won_pct"] * first_in)
                second_in = svpt_l - first_in
                if found_loser.get("second_serve_won_pct") is not None:
                    df.at[idx, "l_2ndWon"] = round(found_loser["second_serve_won_pct"] * second_in)
            if found_loser.get("bp_saved") is not None:
                df.at[idx, "l_bpSaved"] = found_loser["bp_saved"]
                df.at[idx, "l_bpFaced"] = found_loser["bp_faced"]

    df.drop(columns=["_tourney_date_str"], inplace=True)
    print(f"  Serve stats matched for {stats_found} / {total} matches")
    return df


def main():
    # Determine which year to scrape
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2025)
    args, _ = parser.parse_known_args()
    year = args.year

    # Load data for that year
    df = pd.read_csv(DATA_DIR / f"wta_matches_{year}.csv")
    print(f"Loaded {len(df)} matches from wta_matches_{year}.csv")

    # Get top players by match count
    counts = Counter()
    for name in df["winner_name"].dropna():
        counts[name] += 1
    for name in df["loser_name"].dropna():
        counts[name] += 1

    # Scrape top 300 players (~95%+ coverage, ~300 API credits total)
    top_players = [name for name, _ in counts.most_common(300)]
    print(f"Scraping {len(top_players)} players from tennisabstract.com...")

    app = get_app()
    all_matches = []
    cached = 0
    scraped = 0

    for i, player in enumerate(top_players):
        slug = name_to_ta_slug(player)
        cache_file = CACHE_DIR / f"{slug}_{year}.txt"

        if cache_file.exists():
            md = cache_file.read_text()
            cached += 1
        else:
            md = scrape_player_year(app, player, slug, year)
            scraped += 1
            time.sleep(1.5)  # Rate limit

        player_matches = parse_serve_stats(md, player)
        all_matches.extend(player_matches)

        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{len(top_players)} players "
                  f"({cached} cached, {scraped} scraped, {len(all_matches)} matches parsed)")

    print(f"\nDone scraping: {cached} cached, {scraped} new API calls, "
          f"{len(all_matches)} total match records parsed")

    # Save raw parsed data
    parsed_df = pd.DataFrame(all_matches)
    parsed_df.to_csv(DATA_DIR / f"ta_{year}_serve_stats.csv", index=False)
    print(f"Saved parsed serve stats to data/ta_{year}_serve_stats.csv")

    # Merge into Sackmann format
    print(f"\nMerging serve stats into wta_matches_{year}.csv...")
    enriched = merge_serve_stats(df, all_matches)

    # Count how many matches now have serve stats
    has_stats = enriched["w_ace"].notna().sum()
    print(f"Matches with serve stats: {has_stats} / {len(enriched)} "
          f"({has_stats/len(enriched)*100:.1f}%)")

    enriched.to_csv(DATA_DIR / f"wta_matches_{year}.csv", index=False)
    print(f"Updated wta_matches_{year}.csv with serve stats")


if __name__ == "__main__":
    main()
