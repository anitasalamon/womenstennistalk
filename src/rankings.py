"""
WTA Ranking System - Official, Live, and Race computations.

Three ranking views:
  1. Official Ranking - 52-week rolling, best 16 results, updates every Monday
  2. Live Ranking    - Official adjusted in real-time for current tournament
                       results and defending points being dropped
  3. WTA Race        - Season-only points (resets Jan 1), determines WTA Finals
                       qualification

Usage:
    from src.rankings import (
        WTA_POINTS, get_points, compute_race,
        compute_live_ranking, import_official_ranking_pdf,
    )
"""

import sqlite3
import re
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

DB_PATH = Path(__file__).parent.parent / 'tennis.db'
DATA_DIR = Path(__file__).parent.parent / 'data'


# ---- WTA Points Table (2024+ system) ----
# Points awarded by tournament level and round reached.
# Level codes match Sackmann's tourney_level field.

WTA_POINTS = {
    # Grand Slam (128 draw)
    'G': {
        'W': 2000, 'F': 1300, 'SF': 800, 'QF': 400,
        'R16': 200, 'R32': 130, 'R64': 70, 'R128': 10,
    },
    # WTA 1000 / Premier Mandatory (64-96 draw)
    'PM': {
        'W': 1000, 'F': 650, 'SF': 390, 'QF': 215,
        'R16': 120, 'R32': 65, 'R64': 35, 'R128': 10,
    },
    # WTA 500 / Premier (32 draw)
    'P': {
        'W': 500, 'F': 325, 'SF': 195, 'QF': 108,
        'R16': 60, 'R32': 1,
    },
    # WTA 250 / International (32 draw)
    'I': {
        'W': 250, 'F': 163, 'SF': 98, 'QF': 54,
        'R16': 30, 'R32': 1,
    },
    # WTA 125
    '125': {
        'W': 160, 'F': 95, 'SF': 57, 'QF': 29,
        'R16': 15, 'R32': 1,
    },
    # WTA Finals
    'F': {
        'W': 1500, 'F': 1080, 'SF': 780,
        'RR': 200,  # per round-robin win
    },
}

# Map round codes to a numeric order (higher = further in tournament)
ROUND_ORDER = {
    'R128': 1, 'R64': 2, 'R32': 3, 'R16': 4,
    'QF': 5, 'SF': 6, 'F': 7, 'W': 8, 'RR': 3,
}


def get_points(tourney_level, round_reached):
    """Get WTA ranking points for a tournament level and round.

    Args:
        tourney_level: Sackmann level code ('G', 'PM', 'P', 'I', 'F', '125')
        round_reached: Round code ('R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F', 'W')

    Returns:
        Points awarded (int), or 0 if not found.
    """
    level_pts = WTA_POINTS.get(tourney_level, {})
    return level_pts.get(round_reached, 0)


_NEXT_ROUND = {
    'R128': 'R64', 'R64': 'R32', 'R32': 'R16', 'R16': 'QF',
    'QF': 'SF', 'SF': 'F', 'F': 'W',
}


def _best_round_for_player(matches_df, player_name, tourney_id):
    """Determine a player's best round at a tournament.

    For completed tournaments: the winner returns 'W', losers return
    the round they lost in.
    For in-progress tournaments: a player who hasn't lost returns the
    round AFTER their latest win (the round they've reached).
    """
    t_matches = matches_df[matches_df['tourney_id'] == tourney_id]

    # Matches where this player won
    won = t_matches[t_matches['winner_name'] == player_name]
    # Matches where this player lost
    lost = t_matches[t_matches['loser_name'] == player_name]

    if lost.empty and not won.empty:
        # Player hasn't lost - check if tournament is complete
        has_final = not t_matches[t_matches['round'] == 'F'].empty
        if has_final:
            # Tournament finished and this player never lost = champion
            return 'W'
        else:
            # In-progress tournament - player has reached next round
            # Find their highest winning round
            best_win = max(won['round'].tolist(), key=lambda r: ROUND_ORDER.get(r, 0))
            return _NEXT_ROUND.get(best_win, best_win)

    if not lost.empty:
        # Player lost - their round = the round they lost in
        loss_round = lost.iloc[0]['round']
        return loss_round

    return None


def compute_race(year=2026, db_path=None):
    """Compute WTA Race standings for a given season.

    The Race counts ALL points earned at tournaments in the calendar year,
    starting from zero on Jan 1. This determines WTA Finals qualification.

    Returns:
        DataFrame with columns: player_name, player_id, ioc, race_points,
        tournaments_played, best_result, sorted by race_points DESC.
    """
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Get all matches from the year (main draw only)
    matches = pd.read_sql_query(
        """SELECT tourney_id, tourney_name, tourney_level, round,
                  winner_name, winner_id, winner_ioc,
                  loser_name, loser_id, loser_ioc
           FROM matches
           WHERE year = ? AND source = 'main'
           ORDER BY tourney_date, match_num""",
        conn, params=(year,)
    )
    conn.close()

    if matches.empty:
        return pd.DataFrame()

    # Find all unique (player, tournament) combinations
    player_tourneys = defaultdict(lambda: defaultdict(dict))

    for tourney_id in matches['tourney_id'].unique():
        t_matches = matches[matches['tourney_id'] == tourney_id]
        t_level = t_matches.iloc[0]['tourney_level']
        t_name = t_matches.iloc[0]['tourney_name']

        # All players who appeared in this tournament
        players = set()
        for _, m in t_matches.iterrows():
            players.add((m['winner_name'], m['winner_id'], m['winner_ioc']))
            players.add((m['loser_name'], m['loser_id'], m['loser_ioc']))

        for pname, pid, pioc in players:
            best_round = _best_round_for_player(t_matches, pname, tourney_id)
            if best_round:
                pts = get_points(t_level, best_round)
                player_tourneys[pname]['id'] = pid
                player_tourneys[pname]['ioc'] = pioc
                player_tourneys[pname].setdefault('results', []).append({
                    'tournament': t_name,
                    'tourney_id': tourney_id,
                    'level': t_level,
                    'round': best_round,
                    'points': pts,
                })

    # Aggregate
    rows = []
    for pname, data in player_tourneys.items():
        results = data.get('results', [])
        total_pts = sum(r['points'] for r in results)
        n_tourneys = len(results)
        # Best result = highest points single tournament
        best = max(results, key=lambda r: r['points']) if results else None
        rows.append({
            'player_name': pname,
            'player_id': data.get('id'),
            'ioc': data.get('ioc', ''),
            'race_points': total_pts,
            'tournaments_played': n_tourneys,
            'best_result': f"{best['tournament']} ({best['round']})" if best else '',
        })

    df = pd.DataFrame(rows)
    df = df.sort_values('race_points', ascending=False).reset_index(drop=True)
    df.index += 1  # 1-based rank
    df.index.name = 'race_rank'
    return df


def get_official_ranking(ranking_date=None, db_path=None):
    """Get official WTA rankings for a specific Monday.

    Args:
        ranking_date: YYYYMMDD int. If None, returns the latest available.

    Returns:
        DataFrame with: rank, player_name, player_id, points, ioc
    """
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)

    if ranking_date is None:
        ranking_date = conn.execute(
            'SELECT MAX(ranking_date) FROM rankings'
        ).fetchone()[0]

    rows = conn.execute("""
        SELECT r.rank, r.points, r.player_id, p.full_name, p.ioc
        FROM rankings r
        LEFT JOIN players p ON r.player_id = p.player_id
        WHERE r.ranking_date = ?
        ORDER BY r.rank
    """, (ranking_date,)).fetchall()
    conn.close()

    df = pd.DataFrame(rows, columns=['rank', 'points', 'player_id', 'player_name', 'ioc'])
    return df, ranking_date


def compute_live_ranking(official_date=None, db_path=None):
    """Compute live WTA rankings.

    Live ranking = Official Monday ranking
                   - defending points (from same tournament last year)
                   + points earned at current/recent tournaments this week

    Args:
        official_date: YYYYMMDD of the Monday ranking to start from.

    Returns:
        DataFrame with: live_rank, player_name, player_id, official_points,
        points_added, points_dropped, live_points, change
    """
    if db_path is None:
        db_path = DB_PATH

    official, off_date = get_official_ranking(official_date, db_path)
    if official.empty:
        return pd.DataFrame()

    conn = sqlite3.connect(db_path)

    # Find tournaments happening after the official ranking date
    # These are "in progress" or completed since Monday
    off_year = off_date // 10000
    current_year = off_year

    # Get matches played after the official ranking date
    recent_matches = pd.read_sql_query(
        """SELECT tourney_id, tourney_name, tourney_level, tourney_date,
                  round, winner_name, winner_id, loser_name, loser_id
           FROM matches
           WHERE year = ? AND source = 'main' AND tourney_date >= ?
           ORDER BY tourney_date, match_num""",
        conn, params=(current_year, off_date)
    )

    # Get defending tournament results from last year
    # (tournaments that started this week last year)
    defending_matches = pd.read_sql_query(
        """SELECT tourney_id, tourney_name, tourney_level, tourney_date,
                  round, winner_name, winner_id, loser_name, loser_id
           FROM matches
           WHERE year = ? AND source = 'main'
           ORDER BY tourney_date, match_num""",
        conn, params=(current_year - 1,)
    )
    conn.close()

    # Compute points earned since Monday
    points_added = defaultdict(int)
    if not recent_matches.empty:
        for tourney_id in recent_matches['tourney_id'].unique():
            t_matches = recent_matches[recent_matches['tourney_id'] == tourney_id]
            t_level = t_matches.iloc[0]['tourney_level']

            players = set()
            for _, m in t_matches.iterrows():
                players.add(m['winner_name'])
                players.add(m['loser_name'])

            for pname in players:
                best_round = _best_round_for_player(t_matches, pname, tourney_id)
                if best_round:
                    pts = get_points(t_level, best_round)
                    points_added[pname] += pts

    # Compute defending points (from same tournament last year)
    # Match by tourney_num (from tourney_id: "YYYY-NUM") since names differ
    # between Sackmann ("Miami") and scraped data ("Miami Open")
    points_dropped = defaultdict(int)
    if not recent_matches.empty and not defending_matches.empty:
        current_tourney_nums = set()
        for tid in recent_matches['tourney_id'].unique():
            parts = str(tid).split('-')
            if len(parts) >= 2:
                current_tourney_nums.add(parts[-1])

        for t_num in current_tourney_nums:
            # Find matching tournament in last year's data by tourney number
            last_year = defending_matches[
                defending_matches['tourney_id'].apply(
                    lambda x: str(x).split('-')[-1] == t_num if pd.notna(x) else False
                )
            ]
            if last_year.empty:
                continue
            t_level = last_year.iloc[0]['tourney_level']
            last_tourney_id = last_year.iloc[0]['tourney_id']

            players = set()
            for _, m in last_year.iterrows():
                players.add(m['winner_name'])
                players.add(m['loser_name'])

            for pname in players:
                best_round = _best_round_for_player(
                    last_year, pname, last_tourney_id)
                if best_round:
                    pts = get_points(t_level, best_round)
                    points_dropped[pname] += pts

    # Build live ranking
    rows = []
    for _, row in official.iterrows():
        pname = row['player_name']
        off_pts = row['points']
        added = points_added.get(pname, 0)
        dropped = points_dropped.get(pname, 0)
        live_pts = off_pts - dropped + added

        rows.append({
            'player_name': pname,
            'player_id': row['player_id'],
            'ioc': row['ioc'],
            'official_rank': row['rank'],
            'official_points': off_pts,
            'points_added': added,
            'points_dropped': dropped,
            'live_points': live_pts,
        })

    # Also add players who earned points but weren't in the official ranking
    official_names = set(official['player_name'])
    for pname, pts in points_added.items():
        if pname not in official_names:
            rows.append({
                'player_name': pname,
                'player_id': None,
                'ioc': '',
                'official_rank': 9999,
                'official_points': 0,
                'points_added': pts,
                'points_dropped': 0,
                'live_points': pts,
            })

    df = pd.DataFrame(rows)
    df = df.sort_values('live_points', ascending=False).reset_index(drop=True)
    df.index += 1
    df.index.name = 'live_rank'

    # Compute rank change
    df['change'] = df['official_rank'] - df.index

    return df


def import_official_ranking_from_csv(csv_path, ranking_date, db_path=None):
    """Import an official ranking CSV into the database.

    Expected columns: ranking_date, rank, player (player_id), points
    """
    if db_path is None:
        db_path = DB_PATH

    df = pd.read_csv(csv_path, low_memory=False)
    conn = sqlite3.connect(db_path)

    rows = []
    for _, r in df.iterrows():
        rows.append((
            ranking_date,
            int(r['rank']),
            int(r['player']),
            int(r['points']),
            int(r.get('tours', 0)) if pd.notna(r.get('tours')) else 0,
        ))

    conn.executemany(
        'INSERT OR REPLACE INTO rankings VALUES (?,?,?,?,?)', rows
    )
    conn.commit()
    conn.close()
    return len(rows)


# ---- March 16, 2026 Official Rankings (from WTA PDF) ----
# Top 50 extracted from Singles_Numeric.pdf

OFFICIAL_RANKING_20260316 = [
    # (rank, player_name, player_id, ioc, points, tournaments)
    (1, 'Aryna Sabalenka', 214544, 'BLR', 11025, 20),
    (2, 'Elena Rybakina', 214981, 'KAZ', 7783, 22),
    (3, 'Iga Swiatek', 216347, 'POL', 7413, 20),
    (4, 'Coco Gauff', 221103, 'USA', 6748, 20),
    (5, 'Jessica Pegula', 202468, 'USA', 6678, 22),
    (6, 'Amanda Anisimova', 216153, 'USA', 6180, 21),
    (7, 'Jasmine Paolini', 211148, 'ITA', 4232, 20),
    (8, 'Elina Svitolina', 202494, 'UKR', 4020, 16),
    (9, 'Victoria Mboko', 239475, 'CAN', 3351, 21),
    (10, 'Mirra Andreeva', 259799, 'RUS', 3066, 20),
    (11, 'Ekaterina Alexandrova', 206420, 'RUS', 2918, 26),
    (12, 'Belinda Bencic', 202505, 'SUI', 2803, 19),
    (13, 'Linda Noskova', 222328, 'CZE', 2801, 23),
    (14, 'Karolina Muchova', 214096, 'CZE', 2668, 16),
    (15, 'Naomi Osaka', 211768, 'JPN', 2434, 21),
    (16, 'Clara Tauson', 220704, 'DEN', 2095, 24),
    (17, 'Iva Jovic', 260300, 'USA', 2070, 21),
    (18, 'Madison Keys', 201619, 'USA', 2026, 19),
    (19, 'Elise Mertens', 210722, 'BEL', 1936, 22),
    (20, 'Diana Shnaider', 223670, 'RUS', 1898, 25),
    (21, 'Anna Kalinskaya', 214939, 'RUS', 1868, 22),
    (22, 'Liudmila Samsonova', 214643, 'RUS', 1845, 23),
    (23, 'Emma Raducanu', 221054, 'GBR', 1680, 23),
    (24, 'Jelena Ostapenko', 211533, 'LAT', 1655, 21),
    (25, 'Leylah Fernandez', 220367, 'CAN', 1598, 27),
    (26, 'Qinwen Zheng', 221012, 'CHN', 1553, 15),
    (27, 'Emma Navarro', 215613, 'USA', 1550, 27),
    (28, 'Marta Kostyuk', 216146, 'UKR', 1528, 18),
    (29, 'Alexandra Eala', 223253, 'PHI', 1525, 28),
    (30, 'Cristina Bucsa', 213710, 'ESP', 1446, 27),
    (31, 'Maya Joint', 233741, 'AUS', 1445, 29),
    (32, 'Marie Bouzkova', 213631, 'CZE', 1425, 24),
    (33, 'Maria Sakkari', 206289, 'GRE', 1410, 25),
    (34, 'Xinyi Wang', 264050, 'CHN', 1383, 25),
    (35, 'Sorana Cirstea', 201514, 'ROU', 1374, 23),
    (36, 'Jaqueline Cristian', 211713, 'ROU', 1367, 26),
    (37, 'Magdalena Frech', 211684, 'POL', 1348, 24),
    (38, 'Lois Boisson', 222391, 'FRA', 1345, 21),
    (39, 'Ann Li', 215983, 'USA', 1333, 27),
    (40, 'Janice Tjen', 222145, 'INA', 1330, 27),
    (41, 'Sara Bejlek', 239383, 'CZE', 1326, 20),
    (42, 'Katerina Siniakova', 211701, 'CZE', 1324, 23),
    (43, 'Marketa Vondrousova', 214954, 'CZE', 1263, 14),
    (44, 'Elisabetta Cocciaretto', 220714, 'ITA', 1255, 28),
    (45, 'Hailey Baptiste', 221024, 'USA', 1244, 25),
    (46, 'Sofia Kenin', 213550, 'USA', 1242, 26),
    (47, 'Peyton Stearns', 220548, 'USA', 1237, 20),
    (48, 'Jessica Bouzas Maneiro', 222601, 'ESP', 1227, 24),
    (49, 'Tereza Valentova', 238184, 'CZE', 1217, 18),
    (50, 'Magda Linette', 202663, 'POL', 1209, 24),
]


def import_march_2026_ranking(db_path=None):
    """Import the March 16, 2026 official ranking from PDF data."""
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)
    ranking_date = 20260316

    # Delete existing entries for this date (idempotent)
    conn.execute('DELETE FROM rankings WHERE ranking_date = ?', (ranking_date,))

    rows = []
    for rank, name, pid, ioc, points, tourneys in OFFICIAL_RANKING_20260316:
        rows.append((ranking_date, rank, pid, points, tourneys))

    conn.executemany('INSERT INTO rankings VALUES (?,?,?,?,?)', rows)
    conn.commit()
    conn.close()
    return len(rows)


def print_rankings(view='official', year=2026, limit=20, db_path=None):
    """Print rankings in a formatted table.

    Args:
        view: 'official', 'live', or 'race'
        year: Year for race computation
        limit: Number of rows to show
    """
    if view == 'official':
        df, date = get_official_ranking(db_path=db_path)
        print(f"\n{'='*60}")
        print(f"  WTA Official Ranking (as of {date})")
        print(f"{'='*60}")
        for _, r in df.head(limit).iterrows():
            print(f"  {int(r['rank']):>3d}  {r['player_name']:25s} ({r['ioc']})  {int(r['points']):>6,d} pts")

    elif view == 'live':
        df = compute_live_ranking(db_path=db_path)
        print(f"\n{'='*60}")
        print(f"  WTA Live Ranking")
        print(f"{'='*60}")
        for idx, r in df.head(limit).iterrows():
            chg = r['change']
            chg_str = f"+{int(chg)}" if chg > 0 else str(int(chg)) if chg < 0 else "  "
            added = f"+{int(r['points_added'])}" if r['points_added'] else ""
            dropped = f"-{int(r['points_dropped'])}" if r['points_dropped'] else ""
            print(f"  {idx:>3d} ({chg_str:>3s})  {r['player_name']:25s}  "
                  f"{int(r['live_points']):>6,d} pts  {added:>6s} {dropped:>6s}")

    elif view == 'race':
        df = compute_race(year, db_path=db_path)
        print(f"\n{'='*60}")
        print(f"  WTA Race to the Finals {year}")
        print(f"{'='*60}")
        for idx, r in df.head(limit).iterrows():
            print(f"  {idx:>3d}  {r['player_name']:25s} ({r['ioc']})  "
                  f"{int(r['race_points']):>5,d} pts  {int(r['tournaments_played'])} trn  "
                  f"{r['best_result']}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='WTA Rankings')
    parser.add_argument('--view', choices=['official', 'live', 'race'],
                        default='official')
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--import-march', action='store_true',
                        help='Import March 16 2026 ranking from PDF data')
    args = parser.parse_args()

    if args.import_march:
        n = import_march_2026_ranking()
        print(f"Imported {n} rankings for March 16, 2026")

    print_rankings(args.view, args.year, args.limit)
