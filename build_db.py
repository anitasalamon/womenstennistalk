"""
Build SQLite database from Sackmann WTA CSV files.

Usage:
    python build_db.py                  # Full rebuild from all CSVs
    python build_db.py --since 2020     # Only import matches from 2020+
    python build_db.py --info           # Show DB stats

Creates tennis.db — a single file that unifies:
  - 150K+ matches (1968-2026)
  - 70K players
  - Rankings history
  - Name aliases for scraped data normalization
  - Tournament metadata with calendar dates

CSVs remain the source of truth. Re-run this script any time to refresh.
"""

import argparse
import glob
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

DB_PATH = Path(__file__).parent / 'tennis.db'
DATA_DIR = Path(__file__).parent / 'data'

# ── Name aliases: scraped variants → Sackmann canonical ──
NAME_ALIASES = {
    'Maria Camila Osorio Serrano': ('Camila Osorio', 215785),
    'McCartney Kessler':           ('Mccartney Kessler', 220520),
    'Catherine McNally':           ('Caty Mcnally', 216083),
    'Caty McNally':                ('Caty Mcnally', 216083),
}

# ── Tournament metadata ──
TOURNAMENT_META = {
    '580':  ('Australian Open', 'Hard', 'G'),
    '520':  ('Roland Garros', 'Clay', 'G'),
    '540':  ('Wimbledon', 'Grass', 'G'),
    '560':  ('Us Open', 'Hard', 'G'),
    '609':  ('Indian Wells', 'Hard', 'PM'),
    '902':  ('Miami Open', 'Hard', 'PM'),
    '1038': ('Madrid', 'Clay', 'PM'),
    '709':  ('Rome', 'Clay', 'PM'),
    '1020': ('Beijing', 'Hard', 'PM'),
    '1017': ('Cincinnati', 'Hard', 'PM'),
    '806':  ('Toronto', 'Hard', 'PM'),
    '1003': ('Doha', 'Hard', 'PM'),
    '718':  ('Dubai', 'Hard', 'PM'),
}


def create_schema(conn):
    """Create all tables and indexes."""
    conn.executescript("""
        DROP TABLE IF EXISTS matches;
        DROP TABLE IF EXISTS players;
        DROP TABLE IF EXISTS rankings;
        DROP TABLE IF EXISTS name_aliases;
        DROP TABLE IF EXISTS tournaments;

        CREATE TABLE players (
            player_id   INTEGER PRIMARY KEY,
            name_first  TEXT,
            name_last   TEXT,
            full_name   TEXT,
            hand        TEXT,
            dob         INTEGER,    -- YYYYMMDD
            ioc         TEXT,
            height      REAL,
            wikidata_id TEXT
        );

        CREATE TABLE matches (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            tourney_id      TEXT,
            tourney_name    TEXT,
            surface         TEXT,
            draw_size       INTEGER,
            tourney_level   TEXT,
            tourney_date    INTEGER,    -- YYYYMMDD
            match_num       INTEGER,
            winner_id       INTEGER,
            winner_seed     TEXT,
            winner_entry    TEXT,
            winner_name     TEXT,
            winner_hand     TEXT,
            winner_ht       REAL,
            winner_ioc      TEXT,
            winner_age      REAL,
            loser_id        INTEGER,
            loser_seed      TEXT,
            loser_entry     TEXT,
            loser_name      TEXT,
            loser_hand      TEXT,
            loser_ht        REAL,
            loser_ioc       TEXT,
            loser_age       REAL,
            score           TEXT,
            best_of         INTEGER,
            round           TEXT,
            minutes         INTEGER,
            w_ace           INTEGER,
            w_df            INTEGER,
            w_svpt          INTEGER,
            w_1stIn         INTEGER,
            w_1stWon        INTEGER,
            w_2ndWon        INTEGER,
            w_SvGms         INTEGER,
            w_bpSaved       INTEGER,
            w_bpFaced       INTEGER,
            l_ace           INTEGER,
            l_df            INTEGER,
            l_svpt          INTEGER,
            l_1stIn         INTEGER,
            l_1stWon        INTEGER,
            l_2ndWon        INTEGER,
            l_SvGms         INTEGER,
            l_bpSaved       INTEGER,
            l_bpFaced       INTEGER,
            winner_rank     INTEGER,
            winner_rank_points  INTEGER,
            loser_rank      INTEGER,
            loser_rank_points   INTEGER,
            source          TEXT DEFAULT 'main',
            year            INTEGER
        );

        CREATE TABLE rankings (
            ranking_date    INTEGER,    -- YYYYMMDD
            rank            INTEGER,
            player_id       INTEGER,
            points          INTEGER,
            tours           INTEGER
        );

        CREATE TABLE name_aliases (
            variant         TEXT PRIMARY KEY,
            canonical_name  TEXT NOT NULL,
            player_id       INTEGER
        );

        CREATE TABLE tournaments (
            tourney_num     TEXT,
            name            TEXT,
            surface         TEXT,
            level           TEXT,
            PRIMARY KEY (tourney_num)
        );

        -- Indexes for common queries
        CREATE INDEX idx_matches_tourney_date ON matches(tourney_date DESC, match_num DESC);
        CREATE INDEX idx_matches_winner_id ON matches(winner_id);
        CREATE INDEX idx_matches_loser_id ON matches(loser_id);
        CREATE INDEX idx_matches_winner_name ON matches(winner_name);
        CREATE INDEX idx_matches_loser_name ON matches(loser_name);
        CREATE INDEX idx_matches_tourney_name ON matches(tourney_name);
        CREATE INDEX idx_matches_tourney_id ON matches(tourney_id, match_num);
        CREATE INDEX idx_matches_surface ON matches(surface);
        CREATE INDEX idx_matches_year ON matches(year);
        CREATE INDEX idx_rankings_player ON rankings(player_id, ranking_date DESC);
        CREATE INDEX idx_rankings_date ON rankings(ranking_date, rank);
        CREATE INDEX idx_players_name ON players(full_name);
        CREATE INDEX idx_players_ioc ON players(ioc);
    """)


def _safe_int(val):
    """Convert to int, returning None for NaN/empty."""
    if pd.isna(val) or val == '':
        return None
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


def _safe_float(val):
    """Convert to float, returning None for NaN/empty."""
    if pd.isna(val) or val == '':
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _safe_str(val):
    """Convert to string, returning None for NaN/empty."""
    if pd.isna(val) or val == '':
        return None
    s = str(val).strip()
    return s if s else None


def import_players(conn):
    """Import wta_players.csv."""
    path = DATA_DIR / 'wta_players.csv'
    if not path.exists():
        print("  wta_players.csv not found, skipping")
        return 0

    df = pd.read_csv(path, low_memory=False)
    rows = []
    for _, r in df.iterrows():
        first = _safe_str(r.get('name_first'))
        last = _safe_str(r.get('name_last'))
        full = f"{first} {last}" if first and last else (first or last or '')
        rows.append((
            _safe_int(r['player_id']),
            first, last, full,
            _safe_str(r.get('hand')),
            _safe_int(r.get('dob')),
            _safe_str(r.get('ioc')),
            _safe_float(r.get('height')),
            _safe_str(r.get('wikidata_id')),
        ))

    conn.executemany(
        "INSERT OR REPLACE INTO players VALUES (?,?,?,?,?,?,?,?,?)", rows
    )
    return len(rows)


def import_matches(conn, since_year=1968):
    """Import all wta_matches_YYYY.csv files."""
    total = 0

    # Main draw files
    main_files = sorted(glob.glob(str(DATA_DIR / 'wta_matches_[0-9]*.csv')))
    # Qual/ITF files
    qual_files = sorted(glob.glob(str(DATA_DIR / 'wta_matches_qual_itf_[0-9]*.csv')))

    all_files = [(f, 'main') for f in main_files] + [(f, 'qual_itf') for f in qual_files]

    for filepath, source in all_files:
        fname = Path(filepath).stem
        # Extract year from filename
        parts = fname.replace('wta_matches_', '').replace('qual_itf_', '')
        try:
            year = int(parts)
        except ValueError:
            continue

        if year < since_year:
            continue

        df = pd.read_csv(filepath, low_memory=False)
        if df.empty:
            continue

        rows = []
        for _, r in df.iterrows():
            rows.append((
                _safe_str(r.get('tourney_id')),
                _safe_str(r.get('tourney_name')),
                _safe_str(r.get('surface')),
                _safe_int(r.get('draw_size')),
                _safe_str(r.get('tourney_level')),
                _safe_int(r.get('tourney_date')),
                _safe_int(r.get('match_num')),
                _safe_int(r.get('winner_id')),
                _safe_str(r.get('winner_seed')),
                _safe_str(r.get('winner_entry')),
                _safe_str(r.get('winner_name')),
                _safe_str(r.get('winner_hand')),
                _safe_float(r.get('winner_ht')),
                _safe_str(r.get('winner_ioc')),
                _safe_float(r.get('winner_age')),
                _safe_int(r.get('loser_id')),
                _safe_str(r.get('loser_seed')),
                _safe_str(r.get('loser_entry')),
                _safe_str(r.get('loser_name')),
                _safe_str(r.get('loser_hand')),
                _safe_float(r.get('loser_ht')),
                _safe_str(r.get('loser_ioc')),
                _safe_float(r.get('loser_age')),
                _safe_str(r.get('score')),
                _safe_int(r.get('best_of')),
                _safe_str(r.get('round')),
                _safe_int(r.get('minutes')),
                _safe_int(r.get('w_ace')),
                _safe_int(r.get('w_df')),
                _safe_int(r.get('w_svpt')),
                _safe_int(r.get('w_1stIn')),
                _safe_int(r.get('w_1stWon')),
                _safe_int(r.get('w_2ndWon')),
                _safe_int(r.get('w_SvGms')),
                _safe_int(r.get('w_bpSaved')),
                _safe_int(r.get('w_bpFaced')),
                _safe_int(r.get('l_ace')),
                _safe_int(r.get('l_df')),
                _safe_int(r.get('l_svpt')),
                _safe_int(r.get('l_1stIn')),
                _safe_int(r.get('l_1stWon')),
                _safe_int(r.get('l_2ndWon')),
                _safe_int(r.get('l_SvGms')),
                _safe_int(r.get('l_bpSaved')),
                _safe_int(r.get('l_bpFaced')),
                _safe_int(r.get('winner_rank')),
                _safe_int(r.get('winner_rank_points')),
                _safe_int(r.get('loser_rank')),
                _safe_int(r.get('loser_rank_points')),
                source,
                year,
            ))

        conn.executemany(
            """INSERT INTO matches (
                tourney_id, tourney_name, surface, draw_size, tourney_level,
                tourney_date, match_num,
                winner_id, winner_seed, winner_entry, winner_name, winner_hand,
                winner_ht, winner_ioc, winner_age,
                loser_id, loser_seed, loser_entry, loser_name, loser_hand,
                loser_ht, loser_ioc, loser_age,
                score, best_of, round, minutes,
                w_ace, w_df, w_svpt, w_1stIn, w_1stWon, w_2ndWon, w_SvGms,
                w_bpSaved, w_bpFaced,
                l_ace, l_df, l_svpt, l_1stIn, l_1stWon, l_2ndWon, l_SvGms,
                l_bpSaved, l_bpFaced,
                winner_rank, winner_rank_points, loser_rank, loser_rank_points,
                source, year
            ) VALUES (""" + ",".join(["?"] * 51) + ")",
            rows
        )
        total += len(rows)
        print(f"  {fname}: {len(rows):,} matches ({source})")

    return total


def import_rankings(conn):
    """Import all wta_rankings_*.csv files."""
    total = 0
    files = sorted(glob.glob(str(DATA_DIR / 'wta_rankings_*.csv')))

    for filepath in files:
        df = pd.read_csv(filepath, low_memory=False)
        if df.empty:
            continue

        rows = []
        for _, r in df.iterrows():
            rows.append((
                _safe_int(r.get('ranking_date')),
                _safe_int(r.get('rank')),
                _safe_int(r.get('player')),
                _safe_int(r.get('points')),
                _safe_int(r.get('tours')),
            ))

        conn.executemany(
            "INSERT INTO rankings VALUES (?,?,?,?,?)", rows
        )
        total += len(rows)
        print(f"  {Path(filepath).stem}: {len(rows):,} entries")

    return total


def import_name_aliases(conn):
    """Import hardcoded name aliases."""
    rows = [(v, cn, pid) for v, (cn, pid) in NAME_ALIASES.items()]
    conn.executemany("INSERT OR REPLACE INTO name_aliases VALUES (?,?,?)", rows)
    return len(rows)


def import_tournament_meta(conn):
    """Import tournament metadata."""
    rows = [(num, name, surface, level) for num, (name, surface, level) in TOURNAMENT_META.items()]
    conn.executemany("INSERT OR REPLACE INTO tournaments VALUES (?,?,?,?)", rows)
    return len(rows)


def show_info(db_path):
    """Show database statistics."""
    if not db_path.exists():
        print("tennis.db does not exist. Run: python build_db.py")
        return

    conn = sqlite3.connect(db_path)
    print(f"\n{'='*50}")
    print(f"  tennis.db — {db_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"{'='*50}\n")

    tables = [
        ('matches', 'Matches'),
        ('players', 'Players'),
        ('rankings', 'Rankings'),
        ('name_aliases', 'Name aliases'),
        ('tournaments', 'Tournaments'),
    ]
    for table, label in tables:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {label:<20s} {count:>10,}")

    print()

    # Match year range
    row = conn.execute(
        "SELECT MIN(year), MAX(year), COUNT(DISTINCT year) FROM matches"
    ).fetchone()
    print(f"  Year range: {row[0]}–{row[1]} ({row[2]} years)")

    # Matches by source
    for source, count in conn.execute(
        "SELECT source, COUNT(*) FROM matches GROUP BY source ORDER BY source"
    ):
        print(f"  {source}: {count:,} matches")

    # Top tournaments by match count
    print(f"\n  Top 10 tournaments:")
    for name, count in conn.execute(
        "SELECT tourney_name, COUNT(*) FROM matches GROUP BY tourney_name ORDER BY COUNT(*) DESC LIMIT 10"
    ):
        print(f"    {name:<30s} {count:>6,}")

    # Recent matches
    print(f"\n  5 most recent matches:")
    for row in conn.execute(
        """SELECT tourney_name, round, winner_name, loser_name, score, tourney_date
           FROM matches ORDER BY tourney_date DESC, match_num DESC LIMIT 5"""
    ):
        print(f"    {row[0]} {row[1]}: {row[2]} d. {row[3]} {row[4]}")

    conn.close()


def build(since_year=1968):
    """Full database build."""
    t0 = time.time()
    print(f"Building tennis.db from CSVs (since {since_year})...")

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    print("\n── Schema ──")
    create_schema(conn)
    print("  Tables created")

    print("\n── Players ──")
    n = import_players(conn)
    print(f"  Total: {n:,} players")

    print("\n── Matches ──")
    n = import_matches(conn, since_year)
    print(f"  Total: {n:,} matches")

    print("\n── Rankings ──")
    n = import_rankings(conn)
    print(f"  Total: {n:,} ranking entries")

    print("\n── Metadata ──")
    n = import_name_aliases(conn)
    print(f"  {n} name aliases")
    n = import_tournament_meta(conn)
    print(f"  {n} tournament entries")

    # Import March 2026 official ranking (from WTA PDF)
    print("\n── 2026 Rankings ──")
    try:
        sys.path.insert(0, str(Path(__file__).parent / 'src'))
        from rankings import import_march_2026_ranking
        n = import_march_2026_ranking(DB_PATH)
        print(f"  {n} March 2026 rankings imported")
    except Exception as e:
        print(f"  Skipped March 2026 rankings: {e}")

    conn.commit()
    conn.close()

    elapsed = time.time() - t0
    size_mb = DB_PATH.stat().st_size / 1024 / 1024
    print(f"\n  Done in {elapsed:.1f}s — tennis.db is {size_mb:.1f} MB")
    print(f"  Path: {DB_PATH}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build tennis.db from WTA CSVs')
    parser.add_argument('--since', type=int, default=1968,
                        help='Only import matches from this year onward')
    parser.add_argument('--info', action='store_true',
                        help='Show database statistics')
    args = parser.parse_args()

    if args.info:
        show_info(DB_PATH)
    else:
        build(args.since)
        show_info(DB_PATH)
