#!/usr/bin/env python3
"""Scrape 2025 WTA qualifying/ITF matches from tennisabstract.com via Firecrawl.

Scrapes per-player 2025 match pages, extracts qualifying and ITF matches,
and builds wta_matches_qual_itf_2025.csv in Sackmann format.

Uses the same player page URL as scrape_2025_serve_stats.py:
  https://www.tennisabstract.com/cgi-bin/wplayer-classic.cgi?p={slug}&f=A2025qqC2

This page shows ALL matches for a player in 2025 including qualifying rounds
(Q1, Q2, Q3) and ITF-level tournaments.

Usage:
    python scripts/scrape_2025_qual_itf.py                  # Full run (~300 credits)
    python scripts/scrape_2025_qual_itf.py --n 50           # First 50 players only
    python scripts/scrape_2025_qual_itf.py --build-only     # Build CSV from cache (free)
"""

import json
import os
import re
import sys
import time
import argparse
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

# Rounds that belong in the qualifying/ITF file (not main draw)
QUAL_ITF_ROUNDS = {'Q1', 'Q2', 'Q3', 'Q4'}

# Tournament levels that indicate ITF events
ITF_TOURNEY_PATTERNS = [
    r'W\d+',       # W15, W25, W35, W50, W60, W75, W100
    r'ITF',
    r'\d+ ?K',     # 15K, 25K etc.
]

# Main-tour tournament names (these go in the main matches file, not qual/ITF)
MAIN_TOUR_NAMES = {
    'australian open', 'roland garros', 'wimbledon', 'us open',
    'indian wells', 'miami', 'madrid', 'rome', 'beijing', 'cincinnati',
    'toronto', 'montreal', 'dubai', 'doha', 'charleston', 'stuttgart',
    'san diego', 'wuhan', 'guadalajara', 'zhengzhou', 'osaka', 'tokyo',
    'adelaide', 'brisbane', 'auckland', 'hobart', 'abu dhabi',
    'linz', 'luxembourg', 'moscow', 'eastbourne', 'birmingham',
    'nottingham', 'berlin', 'bad homburg', 'strasbourg', 'lyon',
    'parma', 'rabat', 'bogota', 'budapest', 'palermo', 'lausanne',
    'prague', 'portoroz', 'cleveland', 'seoul', 'tallinn',
    'transylvania', 'tenerife', 'courmayeur', 'guadalajara',
    'monterrey', 'merida', 'san jose', 'silicon valley', 'washington',
    'ningbo', 'jiujiang', 'nanchang',
}


def get_app():
    from firecrawl import FirecrawlApp
    api_key = os.environ.get("FIRECRAWL_API_KEY")
    if not api_key:
        print("ERROR: FIRECRAWL_API_KEY not set", file=sys.stderr)
        sys.exit(1)
    return FirecrawlApp(api_key=api_key)


def name_to_ta_slug(name: str) -> str:
    """Convert 'Aryna Sabalenka' -> 'ArynaSabalenka' for tennisabstract URLs."""
    slug = re.sub(r"[^a-zA-Z ]", "", name)
    return slug.replace(" ", "")


def scrape_player_year(app, name: str, ta_slug: str, year: int = 2025) -> str:
    """Scrape a player's match page for a given year. Caches locally."""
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


def is_qual_or_itf(tournament: str, round_name: str) -> bool:
    """Determine if a match belongs in the qual/ITF file."""
    # Qualifying rounds at any tournament
    if round_name.upper() in QUAL_ITF_ROUNDS:
        return True

    # ITF-level tournaments (all rounds)
    t_lower = tournament.lower().strip()
    for pattern in ITF_TOURNEY_PATTERNS:
        if re.search(pattern, tournament, re.IGNORECASE):
            return True

    # Check if it's NOT a known main-tour event — if unknown, treat as ITF
    if t_lower not in MAIN_TOUR_NAMES and not any(n in t_lower for n in MAIN_TOUR_NAMES):
        # Could be an ITF event with a city name not in our list
        # Heuristic: if tournament name is just a city (no level indicator), skip it
        # since we can't be sure
        pass

    return False


def parse_all_matches(md: str, player_name: str, year: int = 2025) -> list[dict]:
    """Parse all matches from a player's tennisabstract page.

    Returns list of match dicts with player, opponent, date, tournament, round,
    score, surface, win/loss, and serve stats.
    """
    matches = []
    lines = md.split("\n")

    for line in lines:
        if "|" not in line:
            continue

        cells = [c.strip() for c in line.split("|")]
        cells = [c for c in cells if c]

        if len(cells) < 10:
            continue

        # Find date cell
        date_match = re.search(
            r"(\d{1,2})[‑\-]([A-Za-z]{3})[‑\-](\d{4})", cells[0]
        )
        if not date_match:
            continue

        day, month_str, yr = date_match.groups()
        month_map = {
            "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
            "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
        }
        month = month_map.get(month_str[:3])
        if not month:
            continue

        # Tournament name
        tourn_match = re.search(r"\[([^\]]+)\]", cells[1])
        tournament = tourn_match.group(1) if tourn_match else cells[1]

        # Surface
        surface = cells[2].strip() if len(cells) > 2 else ""

        # Round
        round_name = cells[3].strip() if len(cells) > 3 else ""

        # Matchup text — contains opponent and d./l. indicator
        matchup = cells[6] if len(cells) > 6 else ""
        player_last = player_name.split()[-1]

        # Extract opponent name
        opponent = ""
        opp_match = re.findall(r"\[([^\]]+)\]", matchup)
        if opp_match:
            opp_names = [n for n in opp_match if not re.match(r"^[A-Z]{3}$", n)]
            if opp_names:
                opponent = opp_names[0]

        # Determine win/loss
        won = False
        if "d." in matchup:
            before_d = matchup.split("d.")[0]
            won = player_last.lower() in before_d.lower()

        # Score
        score = cells[7] if len(cells) > 7 else ""
        score = re.sub(r"\[.*?\]\(.*?\)", "", score).strip()

        # Serve stats
        stat_cells = cells[8:] if len(cells) > 8 else []

        def parse_pct(s):
            m = re.search(r"([\d.]+)%", s)
            return float(m.group(1)) / 100 if m else None

        def parse_bp(s):
            m = re.search(r"(\d+)/(\d+)", s)
            return (int(m.group(1)), int(m.group(2))) if m else (None, None)

        def parse_duration(s):
            m = re.search(r"(\d+):(\d+)", s)
            return int(m.group(1)) * 60 + int(m.group(2)) if m else None

        stats = {}
        if len(stat_cells) >= 7:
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
            "date": f"{yr}-{month:02d}-{int(day):02d}",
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


def estimate_svpt(score_str):
    """Rough estimate of service points from set scores."""
    if pd.isna(score_str) or not score_str:
        return 30
    games = 0
    sets = re.findall(r"(\d+)-(\d+)", str(score_str))
    for w, l in sets:
        games += int(w) + int(l)
    return max(games * 2, 30)


def build_qual_itf_csv(all_matches: list[dict], year: int = 2025):
    """Build wta_matches_qual_itf_{year}.csv from scraped match data.

    Deduplicates matches (each match appears from both players' perspectives)
    and converts to Sackmann format.
    """
    # Load player info for ID lookup
    players_csv = DATA_DIR / "wta_players.csv"
    player_info = {}
    if players_csv.exists():
        pf = pd.read_csv(players_csv, low_memory=False)
        for _, p in pf.iterrows():
            first = str(p.get('name_first', '')).strip()
            last = str(p.get('name_last', '')).strip()
            if first and last and first != 'nan':
                full = f"{first} {last}"
                player_info[full.lower()] = {
                    'id': int(p['player_id']),
                    'hand': p.get('hand', ''),
                    'ht': p.get('height', ''),
                    'ioc': p.get('ioc', ''),
                }

    def lookup(name):
        info = player_info.get(name.lower(), {})
        return info

    # Filter to qualifying/ITF matches only
    qual_matches = [m for m in all_matches if is_qual_or_itf(m['tournament'], m['round'])]
    print(f"  {len(qual_matches)} qualifying/ITF match records (from {len(all_matches)} total)")

    # Deduplicate: each match appears from both players' perspectives
    # Key: (date, tournament, round, sorted player names)
    seen = set()
    unique_matches = []
    for m in qual_matches:
        players = tuple(sorted([m['player'].lower(), m['opponent'].lower()]))
        key = (m['date'], re.sub(r'[^a-z0-9]', '', m['tournament'].lower()),
               m['round'], players)
        if key in seen:
            continue
        seen.add(key)
        unique_matches.append(m)

    print(f"  {len(unique_matches)} unique matches after deduplication")

    # Normalize round names
    round_map = {
        'F': 'F', 'SF': 'SF', 'QF': 'QF',
        'R16': 'R16', 'R32': 'R32', 'R64': 'R64', 'R128': 'R128',
        'Q1': 'Q1', 'Q2': 'Q2', 'Q3': 'Q3', 'Q4': 'Q4',
        'RR': 'RR',
    }

    # Surface mapping
    surface_map = {
        'hard': 'Hard', 'clay': 'Clay', 'grass': 'Grass', 'carpet': 'Carpet',
        'h': 'Hard', 'c': 'Clay', 'g': 'Grass',
    }

    # Build Sackmann-format rows
    rows = []
    match_num = 1
    for m in unique_matches:
        winner = m['player'] if m['won'] else m['opponent']
        loser = m['opponent'] if m['won'] else m['player']

        if not winner or not loser:
            continue

        # Score from winner perspective
        score = m['score']
        if not m['won'] and score:
            # Flip score
            sets = re.findall(r"(\d+)[‑\-](\d+)", score)
            if sets:
                score = ' '.join(f"{b}-{a}" for a, b in sets)

        w_info = lookup(winner)
        l_info = lookup(loser)

        surface = surface_map.get(m['surface'].lower().strip(), m['surface'])
        rnd = round_map.get(m['round'], m['round'])

        # Estimate serve stats from percentages
        svpt = estimate_svpt(score)
        w_stats = {}
        l_stats = {}

        # The scraped stats belong to m['player'], not necessarily the winner
        if m['won']:
            player_stats = m
        else:
            player_stats = None  # stats are for the loser

        if player_stats and m['won']:
            if player_stats.get('ace_pct') is not None:
                w_stats['w_ace'] = round(player_stats['ace_pct'] * svpt)
            if player_stats.get('df_pct') is not None:
                w_stats['w_df'] = round(player_stats['df_pct'] * svpt)
            if player_stats.get('first_serve_pct') is not None:
                w_stats['w_svpt'] = svpt
                first_in = round(player_stats['first_serve_pct'] * svpt)
                w_stats['w_1stIn'] = first_in
                if player_stats.get('first_serve_won_pct') is not None:
                    w_stats['w_1stWon'] = round(player_stats['first_serve_won_pct'] * first_in)
                second_in = svpt - first_in
                if player_stats.get('second_serve_won_pct') is not None:
                    w_stats['w_2ndWon'] = round(player_stats['second_serve_won_pct'] * second_in)
            if player_stats.get('bp_saved') is not None:
                w_stats['w_bpSaved'] = player_stats['bp_saved']
                w_stats['w_bpFaced'] = player_stats['bp_faced']
        elif player_stats is None:
            # Stats belong to the loser (m['player'] lost)
            pm = m
            if pm.get('ace_pct') is not None:
                l_stats['l_ace'] = round(pm['ace_pct'] * svpt)
            if pm.get('df_pct') is not None:
                l_stats['l_df'] = round(pm['df_pct'] * svpt)
            if pm.get('first_serve_pct') is not None:
                l_stats['l_svpt'] = svpt
                first_in = round(pm['first_serve_pct'] * svpt)
                l_stats['l_1stIn'] = first_in
                if pm.get('first_serve_won_pct') is not None:
                    l_stats['l_1stWon'] = round(pm['first_serve_won_pct'] * first_in)
                second_in = svpt - first_in
                if pm.get('second_serve_won_pct') is not None:
                    l_stats['l_2ndWon'] = round(pm['second_serve_won_pct'] * second_in)
            if pm.get('bp_saved') is not None:
                l_stats['l_bpSaved'] = pm['bp_saved']
                l_stats['l_bpFaced'] = pm['bp_faced']

        date_str = m['date'].replace('-', '')

        row = {
            'tourney_id': '', 'tourney_name': m['tournament'],
            'surface': surface, 'draw_size': 32,
            'tourney_level': '',
            'tourney_date': int(date_str),
            'match_num': match_num,
            'winner_id': w_info.get('id', ''),
            'winner_seed': '', 'winner_entry': '',
            'winner_name': winner,
            'winner_hand': w_info.get('hand', ''),
            'winner_ht': w_info.get('ht', ''),
            'winner_ioc': w_info.get('ioc', ''),
            'winner_age': '',
            'loser_id': l_info.get('id', ''),
            'loser_seed': '', 'loser_entry': '',
            'loser_name': loser,
            'loser_hand': l_info.get('hand', ''),
            'loser_ht': l_info.get('ht', ''),
            'loser_ioc': l_info.get('ioc', ''),
            'loser_age': '',
            'score': score, 'best_of': 3, 'round': rnd,
            'minutes': m.get('duration_minutes', ''),
            'w_ace': '', 'w_df': '', 'w_svpt': '', 'w_1stIn': '',
            'w_1stWon': '', 'w_2ndWon': '', 'w_SvGms': '',
            'w_bpSaved': '', 'w_bpFaced': '',
            'l_ace': '', 'l_df': '', 'l_svpt': '', 'l_1stIn': '',
            'l_1stWon': '', 'l_2ndWon': '', 'l_SvGms': '',
            'l_bpSaved': '', 'l_bpFaced': '',
            'winner_rank': '', 'winner_rank_points': '',
            'loser_rank': '', 'loser_rank_points': '',
        }
        row.update(w_stats)
        row.update(l_stats)
        rows.append(row)
        match_num += 1

    df = pd.DataFrame(rows)
    out_path = DATA_DIR / f"wta_matches_qual_itf_{year}.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {len(df)} matches to {out_path.name}")
    return df


def main():
    parser = argparse.ArgumentParser(description='Scrape 2025 WTA qualifying/ITF data')
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--n", type=int, default=300,
                        help="Number of top players to scrape (default: 300)")
    parser.add_argument("--build-only", action="store_true",
                        help="Build CSV from cached data only (no new scraping)")
    args = parser.parse_args()
    year = args.year

    # Load main matches to identify top players
    main_csv = DATA_DIR / f"wta_matches_{year}.csv"
    if main_csv.exists():
        df = pd.read_csv(main_csv, low_memory=False)
        print(f"Loaded {len(df)} main-draw matches from {main_csv.name}")
    else:
        # Fall back to 2024 player list
        df = pd.read_csv(DATA_DIR / "wta_matches_2024.csv", low_memory=False)
        print(f"No {year} main matches; using 2024 player list")

    # Get top players by match count
    counts = Counter()
    for name in df["winner_name"].dropna():
        counts[name] += 1
    for name in df["loser_name"].dropna():
        counts[name] += 1

    top_players = [name for name, _ in counts.most_common(args.n)]
    print(f"Processing {len(top_players)} players...")

    if not args.build_only:
        app = get_app()
    else:
        app = None

    all_matches = []
    cached = 0
    scraped = 0

    for i, player in enumerate(top_players):
        slug = name_to_ta_slug(player)
        cache_file = CACHE_DIR / f"{slug}_{year}.txt"

        if cache_file.exists():
            md = cache_file.read_text()
            cached += 1
        elif app:
            md = scrape_player_year(app, player, slug, year)
            scraped += 1
            time.sleep(1.5)
        else:
            continue

        player_matches = parse_all_matches(md, player, year)
        all_matches.extend(player_matches)

        if (i + 1) % 25 == 0:
            print(f"  Progress: {i+1}/{len(top_players)} "
                  f"({cached} cached, {scraped} scraped, {len(all_matches)} matches)")

    print(f"\nScraping complete: {cached} cached, {scraped} new, "
          f"{len(all_matches)} total match records")

    # Build the qualifying/ITF CSV
    print(f"\nBuilding wta_matches_qual_itf_{year}.csv...")
    build_qual_itf_csv(all_matches, year)


if __name__ == "__main__":
    main()
