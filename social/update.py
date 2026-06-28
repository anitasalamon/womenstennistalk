"""
WomensTennisTalk — Data Update
Scrapes live rankings and tournament results, merges into canonical CSVs.

Usage:
    export FIRECRAWL_API_KEY=fc-...

    python update.py                              # Full: rankings + discover + scrape + merge
    python update.py --rankings                   # Live rankings only (1 credit)
    python update.py --tournament WTAMiami        # Scrape + merge specific tournament (1 credit)
    python update.py --discover                   # List current tournaments (1 credit)
    python update.py --merge                      # Merge cached JSON into CSVs (free)
    python update.py --report                     # Weekly post ideas (free)
    python update.py --live-scores                # Scrape today's completed scores + stats
    python update.py --live-scores --live-tournament Miami  # Miami matches only
    python update.py --tnns Miami                 # TNNS match pages: discover + stats + merge
    python update.py --tnns-match URL1 URL2       # Scrape specific TNNS match URLs/IDs
"""

import json
import os
import re
import sys
import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stats_engine import WTAStatsEngine

DATA_DIR = Path(__file__).parent.parent / 'data'
LIVE_DIR = DATA_DIR / 'live'

_MAIN_DRAW_ROUNDS = {'R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F'}


# ═══════════════════════════════════════════
# Round detection from official draw
# ═══════════════════════════════════════════

def _build_draw_round_lookup():
    """Build a lookup to determine match round from player names.

    Uses the official Miami 2026 draw from predict_miami.py.
    Returns a function: (winner_name, loser_name) -> round_code or None.
    """
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from predict_miami import MIAMI_DRAW
    except ImportError:
        return None

    # Map player name (lowercased) -> draw position (1-128)
    # Include last-name lookup for fuzzy matching (e.g. "Maria Camila Osorio Serrano" → "Camila Osorio")
    name_to_pos = {}
    lastname_to_pos = {}
    for pos, seed, name in MIAMI_DRAW:
        if name != 'BYE':
            name_to_pos[name.lower()] = pos
            last = name.split()[-1].lower()
            lastname_to_pos.setdefault(last, []).append((pos, name))

    # Build the bracket pairing structure.
    # R128: positions (1,2), (3,4), ..., (127,128) — 64 pairs
    # R64:  each R128 pair winner meets the adjacent pair winner
    #       groups of 4: (1-4), (5-8), ..., (125-128) — 32 pairs
    # R32:  groups of 8
    # R16:  groups of 16
    # QF:   groups of 32
    # SF:   groups of 64
    # F:    groups of 128
    round_group_sizes = [
        ('R128', 2), ('R64', 4), ('R32', 8), ('R16', 16),
        ('QF', 32), ('SF', 64), ('F', 128),
    ]

    # Pre-compute R128 pairs: (pos1, pos2) for each first-round matchup
    r128_pairs = set()
    for i in range(1, 129, 2):
        r128_pairs.add((i, i + 1))

    # Pre-compute all round matchup groups
    # For each round, store which draw positions can meet
    def _get_group(pos, group_size):
        return (pos - 1) // group_size

    def _fuzzy_pos(name):
        """Look up draw position, falling back to fuzzy matching."""
        pos = name_to_pos.get(name.lower())
        if pos is not None:
            return pos
        # Try last name match (only if unique)
        last = name.split()[-1].lower()
        candidates = lastname_to_pos.get(last, [])
        if len(candidates) == 1:
            return candidates[0][0]
        # Try substring match: check if a draw name is contained in the scraped name
        # e.g. "Camila Osorio" in "Maria Camila Osorio Serrano"
        n_lower = name.lower()
        substr_matches = [(p, dn) for dn, p in name_to_pos.items() if dn in n_lower]
        if len(substr_matches) == 1:
            return substr_matches[0][0]
        return None

    # Map BYE positions to the draw position that gets a walkover.
    # If player X had a BYE at adjacent position, X's R128 is a walkover
    # and any match X plays against someone from the same group-of-4 is R64.
    bye_positions = {pos for pos, _, name in MIAMI_DRAW if name == 'BYE'}

    # For qualifier/LL replacements, also check the CSV for players who already
    # have R128 results — if both players already won R128, this must be R64+.
    _csv_path = DATA_DIR / f'wta_matches_2026.csv'

    def _players_with_round(round_code, tourney='Miami Open'):
        """Return set of player names who already have a result in this round."""
        try:
            import csv
            names = set()
            with open(_csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get('tourney_name') == tourney and row.get('round') == round_code:
                        names.add(row['winner_name'].lower())
                        names.add(row['loser_name'].lower())
            return names
        except (FileNotFoundError, KeyError):
            return set()

    def detect_round(winner_name, loser_name):
        wp = _fuzzy_pos(winner_name)
        lp = _fuzzy_pos(loser_name)
        if wp is None or lp is None:
            # Player not in draw — check CSV history to infer round.
            # If both players already have R128 results, this is at least R64.
            r128_players = _players_with_round('R128')
            w_low, l_low = winner_name.lower(), loser_name.lower()
            if w_low in r128_players and l_low in r128_players:
                # Both played R128 already, so this is R64 or later.
                # Can't determine exact round without more context.
                return 'R64'
            return None  # player not in main draw

        # Check if this is an actual R128 pair (adjacent positions)
        pair = (min(wp, lp), max(wp, lp))
        if pair in r128_pairs:
            return 'R128'

        # For later rounds, check the group sizes.
        # But we can only know the exact round if we track who advanced.
        # Without that info, find the earliest round these two COULD meet.
        for round_code, group_size in round_group_sizes[1:]:
            if _get_group(wp, group_size) == _get_group(lp, group_size):
                return round_code

        return None

    return detect_round


# Initialize the round detector (None if draw not available)
_detect_round = _build_draw_round_lookup()
SCRAPE_LOG = LIVE_DIR / 'scrape_log.json'

# ── Name normalization ──
# Map variant spellings → canonical Sackmann name (from wta_players.csv)
NAME_ALIASES = {
    'Maria Camila Osorio Serrano': 'Camila Osorio',
    'McCartney Kessler':           'Mccartney Kessler',
    'Catherine McNally':           'Caty Mcnally',
    'Caty McNally':                'Caty Mcnally',
    'Elena-Gabriela Ruse':         'Elena Gabriela Ruse',
    'Guiomar Maristany':           'Guiomar Maristany Zuleta De Reales',
    'Xinyu Wang':                  'Xinyi Wang',
    'Catherine McNally':           'Caty Mcnally',
}


def _normalize_name(name):
    """Return canonical Sackmann name, applying aliases."""
    return NAME_ALIASES.get(name, name)


# ── 2026 tournament start dates (from WTA official calendar) ──
TOURNAMENT_START_2026 = {
    'WTAAustralianOpen': 20260118, 'WTARolandGarros':   20260524,
    'WTAWimbledon':      20260629, 'WTAUSOpen':          20260830,
    'WTAIndianWells':    20260304, 'WTAMiami':           20260317,
    'WTAMadrid':         20260421, 'WTARome':            20260505,
    'WTABeijing':        20260930, 'WTACincinnati':      20260813,
    'WTAToronto':        20260802, 'WTADoha':            20260208,
    'WTADubai':          20260215, 'WTAStuttgart':       20260413,
    'WTABerlin':         20260615, 'WTAAdelaide':        20260112,
    'WTABrisbane':       20260105, 'WTAAuckland':        20260105,
    'WTATokyo':          20261026, 'WTACharleston':      20260330,
    'WTAEastbourne':     20260622, 'WTASeoul':           20260921,
    'WTARiyadhFinals':   20261107, 'WTAMerida':          20260223,
    'WTAAustin':         20260223, 'WTALinz':            20260406,
}


def _tournament_date(tournament_key, year=2026):
    """Return actual tourney start date instead of scrape timestamp."""
    if year == 2026:
        date = TOURNAMENT_START_2026.get(tournament_key)
        if date:
            return date
    return int(datetime.now().strftime('%Y%m%d'))


# Tournament key -> (Sackmann name, surface, level, tourney_num)
TOURNAMENT_META = {
    'WTAAustralianOpen':  ('Australian Open', 'Hard', 'G', '580'),
    'WTARolandGarros':    ('Roland Garros', 'Clay', 'G', '520'),
    'WTAWimbledon':       ('Wimbledon', 'Grass', 'G', '540'),
    'WTAUSOpen':          ('Us Open', 'Hard', 'G', '560'),
    'WTAIndianWells':     ('Indian Wells', 'Hard', 'PM', '609'),
    'WTAMiami':           ('Miami Open', 'Hard', 'PM', '902'),
    'WTAMadrid':          ('Madrid', 'Clay', 'PM', '1038'),
    'WTARome':            ('Rome', 'Clay', 'PM', '709'),
    'WTABeijing':         ('Beijing', 'Hard', 'PM', '1020'),
    'WTACincinnati':      ('Cincinnati', 'Hard', 'PM', '1017'),
    'WTAToronto':         ('Toronto', 'Hard', 'PM', '806'),
    'WTADoha':            ('Doha', 'Hard', 'PM', '1003'),
    'WTADubai':           ('Dubai', 'Hard', 'PM', '718'),
    'WTAStuttgart':       ('Stuttgart', 'Clay', 'P', '1051'),
    'WTABerlin':          ('Berlin', 'Grass', 'P', '2012'),
    'WTAAdelaide':        ('Adelaide', 'Hard', 'I', '2014'),
    'WTABrisbane':        ('Brisbane', 'Hard', 'I', '800'),
    'WTAAuckland':        ('Auckland', 'Hard', 'I', '1049'),
    'WTATokyo':           ('Tokyo', 'Hard', 'P', '405'),
    'WTACharleston':      ('Charleston', 'Clay', 'P', '804'),
    'WTAEastbourne':      ('Eastbourne', 'Grass', 'I', '710'),
    'WTASeoul':           ('Seoul', 'Hard', 'I', '1024'),
    'WTARiyadhFinals':    ('Riyadh Finals', 'Hard', 'F', '808'),
}

DRAW_SIZES = {'G': 128, 'PM': 64, 'P': 32, 'I': 32, 'F': 8}
DRAW_128 = {'Australian Open', 'Roland Garros', 'Wimbledon', 'Us Open',
            'Indian Wells', 'Miami Open'}


def log_scrape(action, detail, count=0):
    SCRAPE_LOG.parent.mkdir(exist_ok=True)
    log = []
    if SCRAPE_LOG.exists():
        try:
            log = json.loads(SCRAPE_LOG.read_text())
        except json.JSONDecodeError:
            log = []
    log.append({
        'timestamp': datetime.now().isoformat(),
        'action': action, 'detail': detail, 'count': count,
    })
    SCRAPE_LOG.write_text(json.dumps(log[-100:], indent=2))


def already_scraped(tournament_key, year):
    result_file = LIVE_DIR / f'{tournament_key}_{year}_results.json'
    if not result_file.exists():
        return False
    age_hours = (datetime.now().timestamp() - result_file.stat().st_mtime) / 3600
    return age_hours < 6


# ═════════════════════════════════════════════
# Scraping
# ═════════════════════════════════════════════

def scrape_rankings(engine):
    print("\n── LIVE RANKINGS ──")
    rankings = engine.update_data()
    if rankings:
        log_scrape('rankings', 'live-tennis.eu', len(rankings))
        for r in rankings[:5]:
            print(f"  #{r['rank']:>2d}  {r['player_name']:<25s}  {r.get('points', '?')} pts")
    else:
        print("  Failed to scrape rankings")
    return rankings


def scrape_tournament(engine, tournament_key, year=2026, force=False):
    LIVE_DIR.mkdir(exist_ok=True)

    if not force and already_scraped(tournament_key, year):
        print(f"  Already scraped recently, loading cache (use --force to re-scrape)")
        return json.loads((LIVE_DIR / f'{tournament_key}_{year}_results.json').read_text())

    matches = engine.scrape_tournament(tournament_key, year)
    if not matches:
        print(f"  Failed to scrape {tournament_key}")
        return None

    out = LIVE_DIR / f'{tournament_key}_{year}_results.json'
    with open(out, 'w') as f:
        json.dump(matches, f, indent=2, default=str)

    for m in matches:
        if m['round'] in ('F', 'SF'):
            sw = f"({m['winner_seed']}) " if m.get('winner_seed') else ''
            sl = f"({m['loser_seed']}) " if m.get('loser_seed') else ''
            print(f"    {m['round']:>2s}: {sw}{m['winner_name']} d. "
                  f"{sl}{m['loser_name']}  {m['score']}")

    log_scrape('tournament', tournament_key, len(matches))
    return matches


def discover_and_scrape(engine, year=2026, force=False):
    print("\n── TOURNAMENT DISCOVERY ──")
    keys = engine.discover_wta_tournaments(year)
    if not keys:
        print("  No WTA tournaments found")
        return {}

    results = {}
    for key in keys:
        print(f"\n  ── {key} ──")
        matches = scrape_tournament(engine, key, year, force)
        if matches:
            results[key] = matches
    return results


# ═════════════════════════════════════════════
# Merge scraped data → wta_matches_YYYY.csv
# ═════════════════════════════════════════════

def build_name_to_id(engine):
    """Reverse the engine's id_to_name map: 'Aryna Sabalenka' -> 214544."""
    name_to_id = {}
    for pid, name in engine.id_to_name.items():
        name_to_id[name] = pid
    return name_to_id


def _build_dob_lookup():
    """Load player birthdates from wta_players.csv for age computation."""
    players_path = DATA_DIR / 'wta_players.csv'
    if not players_path.exists():
        return {}
    players = pd.read_csv(players_path, low_memory=False)
    lookup = {}
    for _, p in players.iterrows():
        if pd.notna(p.get('player_id')) and pd.notna(p.get('dob')):
            dob = int(p['dob'])
            if dob > 19000001:
                lookup[int(p['player_id'])] = dob
    return lookup


_DOB_LOOKUP = None


def _compute_age(player_id, tourney_date):
    """Compute player age in years from YYYYMMDD birthdate and tourney_date."""
    global _DOB_LOOKUP
    if _DOB_LOOKUP is None:
        _DOB_LOOKUP = _build_dob_lookup()
    if not player_id or pd.isna(player_id) or pd.isna(tourney_date):
        return ''
    dob = _DOB_LOOKUP.get(int(player_id))
    if not dob:
        return ''
    td = int(tourney_date)
    t_y, t_m, t_d = td // 10000, (td % 10000) // 100, td % 100
    d_y, d_m, d_d = dob // 10000, (dob % 10000) // 100, dob % 100
    age = t_y - d_y
    if (t_m, t_d) < (d_m, d_d):
        age -= 1
    return round(age + ((t_m * 30 + t_d) - (d_m * 30 + d_d)) / 365.25, 2)


# ── Ranking lookup ──

_RANK_LOOKUP = None


def _build_rank_lookup():
    """Build player_id -> (rank, points) from most recent rankings."""
    import sqlite3
    db_path = Path(__file__).parent.parent / 'tennis.db'
    if not db_path.exists():
        ranking_files = sorted(DATA_DIR.glob('wta_rankings_*.csv'))
        if not ranking_files:
            return {}
        latest = pd.read_csv(ranking_files[-1], low_memory=False)
        max_date = latest['ranking_date'].max()
        latest = latest[latest['ranking_date'] == max_date]
        return {int(r['player']): (int(r['rank']), int(r['points']))
                for _, r in latest.iterrows() if pd.notna(r['player'])}

    conn = sqlite3.connect(db_path)
    max_date = conn.execute('SELECT MAX(ranking_date) FROM rankings').fetchone()[0]
    rows = conn.execute(
        'SELECT player_id, rank, points FROM rankings WHERE ranking_date = ?',
        (max_date,)
    ).fetchall()
    conn.close()
    return {r[0]: (r[1], r[2]) for r in rows}


def _get_rank(player_id):
    """Return (rank, points) for a player, or ('', '')."""
    global _RANK_LOOKUP
    if _RANK_LOOKUP is None:
        _RANK_LOOKUP = _build_rank_lookup()
    if not player_id or pd.isna(player_id):
        return '', ''
    result = _RANK_LOOKUP.get(int(player_id))
    if result:
        return result[0], result[1]
    return '', ''


def merge_tournament(engine, tournament_key, year=2026):
    """Convert scraped JSON results to Sackmann format and append to CSV."""
    cache_file = LIVE_DIR / f'{tournament_key}_{year}_results.json'
    if not cache_file.exists():
        print(f"  No cached results for {tournament_key}")
        return 0

    matches = json.loads(cache_file.read_text())
    if not matches:
        return 0

    csv_path = DATA_DIR / f'wta_matches_{year}.csv'
    existing = pd.read_csv(csv_path, low_memory=False) if csv_path.exists() else pd.DataFrame()

    # Tournament metadata
    meta = TOURNAMENT_META.get(tournament_key)
    if meta:
        t_name, surface, level, t_num = meta
    else:
        t_name = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', tournament_key.replace('WTA', ''))
        surface, level, t_num = 'Hard', 'I', str(abs(hash(t_name)) % 9000 + 1000)

    tourney_id = f"{year}-{t_num}"
    draw_size = 128 if t_name in DRAW_128 else DRAW_SIZES.get(level, 32)
    tourney_date = _tournament_date(tournament_key, year)

    # Player name -> (id, hand, ht, ioc) lookup
    name_to_id = build_name_to_id(engine)
    player_info = {}
    if not engine.players.empty:
        for _, p in engine.players.iterrows():
            first = str(p.get('name_first', '')).strip()
            last = str(p.get('name_last', '')).strip()
            if first and last and first != 'nan':
                full = f"{first} {last}"
                player_info[full] = {
                    'id': int(p['player_id']),
                    'hand': p.get('hand', ''),
                    'ht': p.get('height', ''),
                    'ioc': p.get('ioc', ''),
                }

    def lookup(name, ioc_fallback=''):
        info = player_info.get(name, {})
        return {
            'id': info.get('id', ''),
            'hand': info.get('hand', ''),
            'ht': info.get('ht', '') if pd.notna(info.get('ht', '')) else '',
            'ioc': info.get('ioc', '') or ioc_fallback,
        }

    # Dedup key: tournament + round + winner + loser
    existing_keys = set()
    if not existing.empty and 'tourney_name' in existing.columns:
        for _, r in existing.iterrows():
            existing_keys.add((
                str(r.get('tourney_name', '')),
                str(r.get('round', '')),
                str(r.get('winner_name', '')),
                str(r.get('loser_name', '')),
            ))

    max_match_num = int(existing['match_num'].max()) + 1 if not existing.empty and 'match_num' in existing.columns else 100

    new_rows = []
    for m in matches:
        # Normalize names to Sackmann canonical form
        m['winner_name'] = _normalize_name(m['winner_name'])
        m['loser_name'] = _normalize_name(m['loser_name'])

        key = (t_name, m['round'], m['winner_name'], m['loser_name'])
        if key in existing_keys:
            continue

        w = lookup(m['winner_name'], m.get('winner_ioc', ''))
        l = lookup(m['loser_name'], m.get('loser_ioc', ''))

        row = {
            'tourney_id': tourney_id, 'tourney_name': t_name,
            'surface': surface, 'draw_size': draw_size,
            'tourney_level': level, 'tourney_date': tourney_date,
            'match_num': max_match_num,
            'winner_id': w['id'], 'winner_seed': m.get('winner_seed', ''),
            'winner_entry': '', 'winner_name': m['winner_name'],
            'winner_hand': w['hand'], 'winner_ht': w['ht'],
            'winner_ioc': w['ioc'], 'winner_age': _compute_age(w['id'], tourney_date),
            'loser_id': l['id'], 'loser_seed': m.get('loser_seed', ''),
            'loser_entry': '', 'loser_name': m['loser_name'],
            'loser_hand': l['hand'], 'loser_ht': l['ht'],
            'loser_ioc': l['ioc'], 'loser_age': _compute_age(l['id'], tourney_date),
            'score': m['score'], 'best_of': 3, 'round': m['round'],
            'minutes': '',
            'w_ace': '', 'w_df': '', 'w_svpt': '', 'w_1stIn': '',
            'w_1stWon': '', 'w_2ndWon': '', 'w_SvGms': '',
            'w_bpSaved': '', 'w_bpFaced': '',
            'l_ace': '', 'l_df': '', 'l_svpt': '', 'l_1stIn': '',
            'l_1stWon': '', 'l_2ndWon': '', 'l_SvGms': '',
            'l_bpSaved': '', 'l_bpFaced': '',
            'winner_rank': _get_rank(w['id'])[0],
            'winner_rank_points': _get_rank(w['id'])[1],
            'loser_rank': _get_rank(l['id'])[0],
            'loser_rank_points': _get_rank(l['id'])[1],
        }
        new_rows.append(row)
        max_match_num += 1

    if not new_rows:
        print(f"  {t_name}: no new matches to merge (all {len(matches)} already in CSV)")
        return 0

    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([existing, new_df], ignore_index=True)
    combined = _apply_draw_seeds(combined)
    combined.to_csv(csv_path, index=False)
    print(f"  {t_name}: merged {len(new_rows)} new matches into {csv_path.name} "
          f"({len(matches) - len(new_rows)} duplicates skipped)")
    log_scrape('merge', tournament_key, len(new_rows))
    return len(new_rows)


def merge_all(engine, year=2026):
    """Merge all cached tournament JSONs into the CSV."""
    print("\n── MERGE TO CSV ──")
    LIVE_DIR.mkdir(exist_ok=True)
    total = 0
    for f in sorted(LIVE_DIR.glob(f'WTA*_{year}_results.json')):
        key = f.stem.replace(f'_{year}_results', '')
        total += merge_tournament(engine, key, year)
    if total == 0:
        print("  Nothing new to merge")
    else:
        print(f"  Total: {total} new matches added to wta_matches_{year}.csv")
    return total


# ═════════════════════════════════════════════
# Live Scores Scraper (TNNSLIVE via Firecrawl)
# ═════════════════════════════════════════════

TNNS_WIDGET_URL = 'https://tnnslive.com/widgets/allscores?host=ltr'


def _parse_match_stats(md_section):
    """Parse expanded match stats from TNNS markdown into a dict."""
    stats = {}
    lines = md_section.split('\n')
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        # Match stat patterns like "Aces\n\n4\n\n3"
        # We look for known stat names and grab the next two values
        stat_map = {
            'Aces': ('w_ace', 'l_ace'),
            'Double Faults': ('w_df', 'l_df'),
            'Dominance Ratio': ('w_dominance', 'l_dominance'),
            'Serve Rating': ('w_serve_rating', 'l_serve_rating'),
            'Return Rating': ('w_return_rating', 'l_return_rating'),
        }
        pct_map = {
            '1st Serve %': ('w_1stIn_pct', 'l_1stIn_pct'),
            '1st Serve Points Won': ('w_1stWon_pct', 'l_1stWon_pct'),
            '2nd Serve Points Won': ('w_2ndWon_pct', 'l_2ndWon_pct'),
            'Break Points Saved': ('w_bpSaved_pct', 'l_bpSaved_pct'),
            'Service Games': ('w_SvGms_pct', 'l_SvGms_pct'),
            '1st Return Points Won': ('w_1stRetWon_pct', 'l_1stRetWon_pct'),
            '2nd Return Points Won': ('w_2ndRetWon_pct', 'l_2ndRetWon_pct'),
            'Break Points Won': ('w_bpWon_pct', 'l_bpWon_pct'),
            'Total Points': ('w_total_pts_pct', 'l_total_pts_pct'),
        }
        if line in stat_map:
            # Grab next two non-empty values
            vals = []
            for j in range(i + 1, min(i + 10, len(lines))):
                v = lines[j].strip()
                if v and v not in stat_map and v not in pct_map and v != 'Magda Linette' and v != 'Varvara Gracheva':
                    try:
                        vals.append(v)
                        if len(vals) == 2:
                            break
                    except ValueError:
                        pass
            if len(vals) == 2:
                wk, lk = stat_map[line]
                try:
                    stats[wk] = int(vals[0])
                    stats[lk] = int(vals[1])
                except ValueError:
                    stats[wk] = vals[0]
                    stats[lk] = vals[1]
        elif line in pct_map:
            vals = []
            for j in range(i + 1, min(i + 10, len(lines))):
                v = lines[j].strip()
                if v and '%' in v:
                    vals.append(v)
                    if len(vals) == 2:
                        break
            if len(vals) == 2:
                wk, lk = pct_map[line]
                stats[wk] = vals[0]
                stats[lk] = vals[1]
    return stats


def _parse_pct_fraction(pct_str):
    """Parse '59% (24/41)' -> (numerator, denominator) or None."""
    m = re.search(r'\((\d+)/(\d+)\)', pct_str)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def _extract_serve_stats(raw_stats):
    """Convert raw TNNS stats to Sackmann CSV format."""
    result = {}

    # Aces and double faults
    result['w_ace'] = raw_stats.get('w_ace', '')
    result['l_ace'] = raw_stats.get('l_ace', '')
    result['w_df'] = raw_stats.get('w_df', '')
    result['l_df'] = raw_stats.get('l_df', '')

    # Parse percentage stats with fractions
    for prefix in ('w', 'l'):
        # 1st serve in: "61% (41/67)" -> svpt=67, 1stIn=41
        pct = raw_stats.get(f'{prefix}_1stIn_pct', '')
        frac = _parse_pct_fraction(pct) if pct else None
        if frac:
            result[f'{prefix}_1stIn'] = frac[0]
            result[f'{prefix}_svpt'] = frac[1]

        # 1st serve won: "59% (24/41)" -> 1stWon=24
        pct = raw_stats.get(f'{prefix}_1stWon_pct', '')
        frac = _parse_pct_fraction(pct) if pct else None
        if frac:
            result[f'{prefix}_1stWon'] = frac[0]

        # 2nd serve won: "50% (13/26)" -> 2ndWon=13
        pct = raw_stats.get(f'{prefix}_2ndWon_pct', '')
        frac = _parse_pct_fraction(pct) if pct else None
        if frac:
            result[f'{prefix}_2ndWon'] = frac[0]

        # Break points saved: "56% (5/9)" -> bpSaved=5, bpFaced=9
        pct = raw_stats.get(f'{prefix}_bpSaved_pct', '')
        frac = _parse_pct_fraction(pct) if pct else None
        if frac:
            result[f'{prefix}_bpSaved'] = frac[0]
            result[f'{prefix}_bpFaced'] = frac[1]

        # Service games: "64% (7/11)" -> SvGms=7 (but Sackmann uses total)
        pct = raw_stats.get(f'{prefix}_SvGms_pct', '')
        frac = _parse_pct_fraction(pct) if pct else None
        if frac:
            result[f'{prefix}_SvGms'] = frac[1]  # total service games

    return result


def scrape_live_scores(engine, tournament_filter=None, year=2026):
    """Scrape completed match scores + detailed stats from TNNSLIVE widget.

    Uses Firecrawl with JS execution to click into matches.
    Returns list of match dicts with scores and serve/return stats.
    """
    import requests

    api_key = os.environ.get('FIRECRAWL_API_KEY')
    if not api_key:
        print("  ERROR: Set FIRECRAWL_API_KEY")
        return None

    print("\n── LIVE SCORES (tnnslive.com) ──")

    # Step 1: Get all completed scores (collapsed view)
    print("  Fetching completed matches...")
    resp = requests.post(
        'https://api.firecrawl.dev/v1/scrape',
        headers={'Authorization': f'Bearer {api_key}',
                 'Content-Type': 'application/json'},
        json={
            'url': TNNS_WIDGET_URL,
            'formats': ['markdown'],
            'waitFor': 10000,
            'actions': [
                {'type': 'wait', 'milliseconds': 5000},
                # Scroll down to ensure all matches load (lazy loading)
                {'type': 'scroll', 'direction': 'down', 'amount': 5000},
                {'type': 'wait', 'milliseconds': 3000},
                {'type': 'scroll', 'direction': 'down', 'amount': 5000},
                {'type': 'wait', 'milliseconds': 2000},
            ],
        },
        timeout=120)

    if resp.status_code != 200:
        print(f"  Scrape failed: {resp.status_code}")
        return None

    md = resp.json().get('data', {}).get('markdown', '')
    if not md:
        print("  Empty response")
        return None

    # Parse completed matches from markdown
    matches = _parse_completed_matches(md, tournament_filter)
    print(f"  Found {len(matches)} completed matches")

    if not matches:
        return []

    # Step 2: Click into each match to get detailed stats
    import time as _time

    MAX_RETRIES = 3
    DELAY_BETWEEN = 3  # seconds between requests to avoid rate limiting

    for i, match in enumerate(matches):
        player = match['winner_name']
        print(f"  [{i+1}/{len(matches)}] Fetching stats: "
              f"{match['winner_name']} d. {match['loser_name']} {match['score']}...")

        stats_fetched = False
        for attempt in range(MAX_RETRIES):
            if attempt > 0:
                wait = DELAY_BETWEEN * (attempt + 1)
                print(f"    Retry {attempt}/{MAX_RETRIES} after {wait}s...")
                _time.sleep(wait)

            resp2 = requests.post(
                'https://api.firecrawl.dev/v1/scrape',
                headers={'Authorization': f'Bearer {api_key}',
                         'Content-Type': 'application/json'},
                json={
                    'url': TNNS_WIDGET_URL,
                    'formats': ['markdown'],
                    'waitFor': 10000,
                    'actions': [
                        {'type': 'wait', 'milliseconds': 5000},
                        {'type': 'executeJavascript', 'script': f"""
                            const divs = document.querySelectorAll('div[dir="auto"]');
                            for (const d of divs) {{
                                if (d.textContent.includes('{player}')) {{
                                    let el = d;
                                    for (let i = 0; i < 6; i++) {{
                                        el = el.parentElement;
                                        if (el && el.getAttribute('tabindex') === '0') {{
                                            el.click();
                                            break;
                                        }}
                                    }}
                                    break;
                                }}
                            }}
                        """},
                        {'type': 'wait', 'milliseconds': 5000},
                    ]
                },
                timeout=150)

            if resp2.status_code == 200:
                md2 = resp2.json().get('data', {}).get('markdown', '')
                if 'Aces' in md2 and 'Double Fault' in md2:
                    # Find the stats section
                    stats_start = md2.find('Key Stats')
                    if stats_start < 0:
                        stats_start = md2.find('Dominance')
                    if stats_start >= 0:
                        stats_end = md2.find('Get match notifications', stats_start)
                        if stats_end < 0:
                            stats_end = stats_start + 3000
                        stats_section = md2[stats_start:stats_end]
                        raw = _parse_match_stats(stats_section)

                        # TNNS widget always shows stats in p1/p2 order.
                        # _parse_match_stats assigns first value → w_, second → l_.
                        # If winner was p2 (not listed first), we need to swap.
                        if not match.get('_winner_was_p1', True):
                            swapped_raw = {}
                            for k, v in raw.items():
                                if k.startswith('w_'):
                                    swapped_raw['l_' + k[2:]] = v
                                elif k.startswith('l_'):
                                    swapped_raw['w_' + k[2:]] = v
                                else:
                                    swapped_raw[k] = v
                            raw = swapped_raw

                        serve = _extract_serve_stats(raw)
                        match['serve_stats'] = serve
                        match['raw_stats'] = raw
                        print(f"    Got stats: aces {serve.get('w_ace','?')}/{serve.get('l_ace','?')}, "
                              f"df {serve.get('w_df','?')}/{serve.get('l_df','?')}")
                        stats_fetched = True
                    else:
                        print(f"    Stats section not found in expanded view")
                        stats_fetched = True  # don't retry — page loaded but no stats
                else:
                    print(f"    No detailed stats available")
                    stats_fetched = True  # don't retry — match has no stats
                break
            elif resp2.status_code in (408, 429, 500, 502, 503):
                # Timeout or rate limit — retry
                print(f"    Request failed ({resp2.status_code}), will retry...")
                continue
            else:
                print(f"    Failed to expand match ({resp2.status_code})")
                break

        if not stats_fetched and attempt == MAX_RETRIES - 1:
            print(f"    Gave up after {MAX_RETRIES} attempts")

        # Pause between requests to avoid rate limiting
        if i < len(matches) - 1:
            _time.sleep(DELAY_BETWEEN)

    # Save results
    LIVE_DIR.mkdir(exist_ok=True)
    tournament_label = tournament_filter or 'all'
    safe = re.sub(r'[^a-zA-Z0-9]', '_', tournament_label.lower())
    out = LIVE_DIR / f'live_scores_{safe}_{datetime.now().strftime("%Y%m%d")}.json'
    with open(out, 'w') as f:
        json.dump(matches, f, indent=2, default=str)
    print(f"  Saved to {out}")
    log_scrape('live_scores', tournament_label, len(matches))

    return matches


def _parse_completed_matches(md, tournament_filter=None):
    """Parse completed match results from TNNS widget markdown."""
    matches = []
    lines = md.split('\n')

    # Find tournament sections and player pairs
    current_tournament = None
    is_wta = False
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Detect tournament headers
        # WTA sections: "WTA Miami", "WTA Indian Wells", etc.
        # ATP sections: "ATP Miami", "ATP Indian Wells", etc.
        if line.startswith('WTA ') and not line.startswith('WTA1000'):
            current_tournament = line.replace('WTA ', '')
            is_wta = True
        elif line.startswith('ATP ') and not line.startswith('ATP1000'):
            current_tournament = line.replace('ATP ', '')
            is_wta = False

        # Only process WTA matches
        if is_wta and 'cdnjs.cloudflare.com/ajax/libs/flag-icon-css' in line:
            match = _try_parse_match(lines, i, current_tournament)
            if match:
                if tournament_filter is None or (
                    current_tournament and
                    tournament_filter.lower() in current_tournament.lower()
                ):
                    matches.append(match)
                i = match.get('_end_idx', i + 1)
                continue
        i += 1

    return matches


def _flip_set(s):
    """Flip a set score from P1-P2 to P2-P1, preserving tiebreak notation.

    Sackmann convention: parenthetical = TB loser's points, always after
    the 7 in the set score.  e.g. 7-6(5) means TB won 7-5, 6-7(5) means
    TB lost 5-7.
    '6-4'     → '4-6'
    '7-6(5)'  → '6-7(5)'   (P1 won TB → flipped: P2 lost TB)
    '6-7(3)'  → '7-6(3)'   (P1 lost TB → flipped: P2 won TB)
    """
    # Match: 7-6(tb)  →  flip to 6-7(tb)
    tb_m = re.match(r'^7-6\((\d+)\)$', s)
    if tb_m:
        return f"6-7({tb_m.group(1)})"
    # Match: 6-7(tb)  →  flip to 7-6(tb)
    tb_m = re.match(r'^6-7\((\d+)\)$', s)
    if tb_m:
        return f"7-6({tb_m.group(1)})"
    # Handle legacy 6(tb)-7 format → normalize to 7-6(tb)
    tb_m = re.match(r'^6\((\d+)\)-7$', s)
    if tb_m:
        return f"7-6({tb_m.group(1)})"
    # Plain score: swap sides
    parts = s.split('-')
    if len(parts) == 2:
        return f"{parts[1]}-{parts[0]}"
    return s  # fallback: don't mangle


def _try_parse_match(lines, start_idx, tournament):
    """Try to parse a two-player match starting at a flag icon line.

    TNNS widget layout per match:
        flag → name → [seed/entry] → flag → name → [seed/entry]
        → p1_s1 → p2_s1 → p1_s2 → p2_s2 → [p1_s3 → p2_s3] → · → ·
    Scores are interleaved by set (p1 score, p2 score for each set).
    """
    # Parse tokens in order — position matters for seed vs score
    tokens = []
    end_idx = start_idx
    flag_count = 0
    dot_count = 0
    for j in range(start_idx, min(start_idx + 30, len(lines))):
        line = lines[j].strip()
        if not line:
            continue
        if 'flag-icon-css' in line:
            m = re.search(r'/flags/4x3/(\w+)\.svg', line)
            if m:
                flag_count += 1
                # A 3rd flag means the next match is starting — stop here
                if flag_count > 2:
                    end_idx = j
                    break
                tokens.append(('flag', m.group(1).upper()))
            continue
        if line.startswith('![') or line.startswith('|'):
            continue
        if line == '·':
            dot_count += 1
            tokens.append(('dot', 0))
            end_idx = j
            # Two dots mark the end of a match
            if dot_count >= 2:
                break
            continue
        if re.match(r'^\d{1,3}$', line):
            tokens.append(('num', int(line)))
            end_idx = j
        elif re.match(r'^[A-Z]', line) and len(line) > 3 and not line.startswith('WTA'):
            tokens.append(('name', line))
            end_idx = j
        elif line in ('WC', 'Q', 'LL', 'SE', 'PR'):
            tokens.append(('entry', line))

    # Walk through tokens to extract: flag, name, [seed], flag, name, [seed], scores...
    p1_ioc = p2_ioc = ''
    p1_name = p2_name = None
    p1_seed = p2_seed = None
    score_nums = []
    phase = 'p1_flag'  # state machine

    for idx, (t_type, t_val) in enumerate(tokens):
        if phase == 'p1_flag' and t_type == 'flag':
            p1_ioc = t_val
            phase = 'p1_name'
        elif phase == 'p1_name' and t_type == 'name':
            p1_name = t_val
            phase = 'p1_seed'
        elif phase == 'p1_seed':
            if t_type == 'entry':
                phase = 'p2_flag'
            elif t_type == 'num' and t_val <= 33:
                # Seed appears before the next flag — check if next token is a flag
                next_is_flag = (idx + 1 < len(tokens) and tokens[idx + 1][0] == 'flag')
                if next_is_flag:
                    p1_seed = t_val
                    phase = 'p2_flag'
                else:
                    # Not a seed — must be a score, but shouldn't happen for p1
                    phase = 'p2_flag'
            elif t_type == 'flag':
                p2_ioc = t_val
                phase = 'p2_name'
        elif phase == 'p2_flag' and t_type == 'flag':
            p2_ioc = t_val
            phase = 'p2_name'
        elif phase == 'p2_name' and t_type == 'name':
            p2_name = t_val
            phase = 'p2_seed'
        elif phase == 'p2_seed':
            if t_type == 'entry':
                phase = 'scores'
            elif t_type == 'num':
                # Seed or first score? Count ALL remaining nums until next flag/dot.
                remaining = []
                for tt, v in tokens[idx + 1:]:
                    if tt in ('flag', 'dot', 'name'):
                        break
                    if tt == 'num':
                        remaining.append(v)

                total_with_this = len(remaining) + 1  # this num + remaining

                # It's a seed if:
                #   - Value > 7 (can't be a set score), OR
                #   - Value 1-7 but remaining nums form complete score pairs
                #     (remaining count is even and >= 4)
                # It's a score if:
                #   - Total count (including this) is even and >= 4
                is_seed = False
                if t_val > 7 and t_val <= 34:
                    # Definitely a seed (set scores max at 7)
                    is_seed = True
                elif t_val <= 7:
                    # Ambiguous zone: could be seed 1-7 or first set score
                    # If remaining count is even and >= 4, this could be a seed
                    # If total_with_this is even and >= 4, this is a score
                    # Prefer treating as score when total makes valid score pairs
                    if total_with_this % 2 == 0 and total_with_this >= 4:
                        is_seed = False  # treat as score
                    elif len(remaining) % 2 == 0 and len(remaining) >= 4:
                        is_seed = True   # treat as seed
                    else:
                        is_seed = False  # fallback: treat as score

                if is_seed:
                    p2_seed = t_val
                    phase = 'scores'
                else:
                    score_nums.append(t_val)
                    phase = 'scores'
            elif t_type == 'dot':
                phase = 'done'
        elif phase == 'scores':
            if t_type == 'num':
                score_nums.append(t_val)
            elif t_type == 'dot' or t_type == 'flag':
                break
        elif phase == 'done':
            break

    if not p1_name or not p2_name:
        return None

    # Scores are interleaved: p1_s1, p2_s1, p1_s2, p2_s2, p1_s3, p2_s3
    # Tiebreak handling: TNNS renders tiebreak superscript as a separate
    # number after the loser's 6, producing patterns like:
    #   P1 won TB:  7, 6, <tb>   or   6, <tb>, 7  (superscript on P2's 6)
    #   P2 won TB:  6, <tb>, 7   or   6, 7, <tb>
    if len(score_nums) < 4:
        return None

    sets = []
    p1_sets_won = 0
    p2_sets_won = 0
    idx = 0
    while idx < len(score_nums) - 1:
        s1, s2 = score_nums[idx], score_nums[idx + 1]
        if s1 > 13 or s2 > 13:
            break

        # Pattern A: P1 got 6, middle num is tiebreak score, then P2's 7
        # Guard: only if s2 > 4, because 6-0 through 6-4 are valid regular sets
        if (s1 == 6 and s2 > 4
                and idx + 2 < len(score_nums) and score_nums[idx + 2] == 7):
            tb = s2
            sets.append(f"6-7({tb})")
            p2_sets_won += 1
            idx += 3
        # Pattern B: P1 got 7, P2 got 6, next is tb score
        elif s1 == 7 and s2 == 6 and idx + 2 < len(score_nums):
            peek = score_nums[idx + 2]
            if peek <= 13:
                sets.append(f"7-6({peek})")
                p1_sets_won += 1
                idx += 3
            else:
                sets.append("7-6")
                p1_sets_won += 1
                idx += 2
        # Pattern C: P2 got 7, P1 got 6, next is tb score
        elif s2 == 7 and s1 == 6 and idx + 2 < len(score_nums):
            peek = score_nums[idx + 2]
            if peek <= 13:
                sets.append(f"6-7({peek})")
                p2_sets_won += 1
                idx += 3
            else:
                sets.append("6-7")
                p2_sets_won += 1
                idx += 2
        else:
            sets.append(f"{s1}-{s2}")
            if s1 > s2:
                p1_sets_won += 1
            elif s2 > s1:
                p2_sets_won += 1
            idx += 2

    if not sets or (p1_sets_won == 0 and p2_sets_won == 0):
        return None

    # Match must be completed (someone won 2 sets in best-of-3, or 3 in best-of-5)
    if p1_sets_won < 2 and p2_sets_won < 2:
        return None

    # Determine winner from set count
    # Track whether winner was p1 (listed first) — needed to assign stats correctly
    winner_was_p1 = p1_sets_won > p2_sets_won
    if winner_was_p1:
        winner, loser = p1_name, p2_name
        w_ioc, l_ioc = p1_ioc, p2_ioc
        w_seed, l_seed = p1_seed, p2_seed
        score = ' '.join(sets)
    else:
        winner, loser = p2_name, p1_name
        w_ioc, l_ioc = p2_ioc, p1_ioc
        w_seed, l_seed = p2_seed, p1_seed
        # Flip each set score for winner perspective
        score = ' '.join(_flip_set(s) for s in sets)

    # Detect round from official draw if available
    detected_round = None
    if _detect_round is not None:
        detected_round = _detect_round(winner, loser)
        # None → one/both players not in main draw → qualifying match
        # 'R128' → confirmed main draw first round (adjacent draw positions)
        # 'R64'/'R32'/etc → earliest round these two could meet in main draw

    return {
        'tournament': tournament or 'Unknown',
        'round': detected_round or 'Q',
        'winner_name': winner,
        'loser_name': loser,
        'winner_ioc': w_ioc,
        'loser_ioc': l_ioc,
        'winner_seed': w_seed,
        'loser_seed': l_seed,
        'score': score,
        '_winner_was_p1': winner_was_p1,  # True if winner was listed first in widget
        '_end_idx': end_idx,  # Skip to where this match's tokens ended
    }


def _is_valid_set_score(a, b):
    """Check if a-b is a valid tennis set score (a >= b)."""
    hi, lo = max(a, b), min(a, b)
    if hi == 7:
        return lo in (5, 6)  # 7-5 or 7-6
    if hi == 6:
        return lo <= 4       # 6-0 through 6-4
    return False              # no one won the set yet


def _validate_matches(matches):
    """Validate scraped matches before merging. Returns (valid, rejected) lists.

    Checks:
    1. Score format — each set must be X-Y with X,Y in 0..7
    2. Score logic  — winner must win majority of sets
    3. Player names — must not be empty or identical
    4. Round sanity — must be a known round code
    """
    VALID_ROUNDS = _MAIN_DRAW_ROUNDS | {'Q', 'Q1', 'Q2', 'Q3'}
    valid, rejected = [], []

    for m in matches:
        issues = []
        w = m.get('winner_name', '').strip()
        l = m.get('loser_name', '').strip()
        score = m.get('score', '').strip()
        rnd = m.get('round', '')

        # Player checks
        if not w or not l:
            issues.append(f"empty player name (w='{w}', l='{l}')")
        if w and l and w.lower() == l.lower():
            issues.append(f"winner and loser are the same player")

        # Round check
        if rnd not in VALID_ROUNDS:
            issues.append(f"unknown round '{rnd}'")

        # Score checks
        if score:
            tokens = score.split()
            is_retirement = any(t.upper() in ('RET', 'W/O', 'DEF', 'WALKOVER')
                                for t in tokens)
            # Only validate set-score tokens (skip RET, W/O, etc.)
            set_tokens = [t for t in tokens if re.match(r'^\d', t)]
            w_sets = l_sets = 0
            for set_idx, s in enumerate(set_tokens):
                # Handle tiebreak scores like "7-6(3)"
                s_clean = re.sub(r'\(\d+\)', '', s)
                parts = s_clean.split('-')
                if len(parts) != 2:
                    issues.append(f"malformed set '{s}'")
                    continue
                try:
                    a, b = int(parts[0]), int(parts[1])
                except ValueError:
                    issues.append(f"non-numeric set '{s}'")
                    continue
                if not (0 <= a <= 7 and 0 <= b <= 7):
                    issues.append(f"set score out of range '{s}'")
                elif a == b:
                    issues.append(f"tied set score '{s}' (should be 7-6 for tiebreak)")
                elif not _is_valid_set_score(a, b):
                    # Allow incomplete last set in retirement matches
                    is_last_set = (set_idx == len(set_tokens) - 1)
                    if not (is_last_set and is_retirement):
                        issues.append(f"impossible set score '{s}'")
                if a > b:
                    w_sets += 1
                elif b > a:
                    l_sets += 1
            # Winner must win majority of sets (unless retirement/walkover)
            if w_sets > 0 or l_sets > 0:
                is_retirement = any(x in score.lower() for x in ['ret', 'w/o', 'def', 'walkover'])
                if not is_retirement and w_sets <= l_sets:
                    issues.append(f"winner won {w_sets} sets vs loser {l_sets} sets")
        else:
            issues.append("empty score")

        if issues:
            print(f"  ⚠ REJECTED: {w} d. {l}  {score}  round={rnd}")
            for iss in issues:
                print(f"      → {iss}")
            m['_rejection_reasons'] = issues
            rejected.append(m)
        else:
            valid.append(m)

    return valid, rejected


def merge_live_scores(engine, matches, year=2026):
    """Merge live-scraped matches (with serve stats) into CSV.

    Main draw matches (round = R128/R64/R32/R16/QF/SF/F) go to wta_matches_{year}.csv.
    Qualifying matches (round = Q or non-main-draw rounds) go to wta_matches_qual_itf_{year}.csv.

    Runs validation on all matches first — invalid matches are rejected with
    detailed warnings so they can be investigated.
    """
    if not matches:
        return 0

    # Validate before merging
    valid, rejected = _validate_matches(matches)
    if rejected:
        print(f"\n  ⚠ {len(rejected)} match(es) REJECTED — fix and re-scrape:")
        for m in rejected:
            print(f"    {m.get('winner_name','?')} d. {m.get('loser_name','?')}  "
                  f"{m.get('score','')}  [{', '.join(m['_rejection_reasons'])}]")
    if not valid:
        print("  No valid matches to merge")
        return 0

    main_draw_rounds = _MAIN_DRAW_ROUNDS
    main_matches = [m for m in valid if m.get('round', 'Q') in main_draw_rounds]
    qual_matches = [m for m in valid if m.get('round', 'Q') not in main_draw_rounds]

    total_merged = 0
    for batch, csv_name in [(main_matches, f'wta_matches_{year}.csv'),
                             (qual_matches, f'wta_matches_qual_itf_{year}.csv')]:
        if not batch:
            continue
        total_merged += _merge_batch(engine, batch, DATA_DIR / csv_name, year)

    return total_merged


def _merge_batch(engine, matches, csv_path, year=2026):
    """Merge a batch of matches into a specific CSV file."""
    if not matches:
        return 0

    existing = pd.read_csv(csv_path, low_memory=False) if csv_path.exists() else pd.DataFrame()

    name_to_id = build_name_to_id(engine)
    player_info = {}
    if not engine.players.empty:
        for _, p in engine.players.iterrows():
            first = str(p.get('name_first', '')).strip()
            last = str(p.get('name_last', '')).strip()
            if first and last and first != 'nan':
                full = f"{first} {last}"
                player_info[full] = {
                    'id': int(p['player_id']),
                    'hand': p.get('hand', ''),
                    'ht': p.get('height', ''),
                    'ioc': p.get('ioc', ''),
                }

    def lookup(name, ioc_fallback=''):
        info = player_info.get(name, {})
        return {
            'id': info.get('id', ''),
            'hand': info.get('hand', ''),
            'ht': info.get('ht', '') if pd.notna(info.get('ht', '')) else '',
            'ioc': info.get('ioc', '') or ioc_fallback,
        }

    existing_keys = set()
    if not existing.empty and 'tourney_name' in existing.columns:
        for _, r in existing.iterrows():
            existing_keys.add((
                str(r.get('tourney_name', '')),
                str(r.get('winner_name', '')),
                str(r.get('loser_name', '')),
            ))

    max_match_num = int(existing['match_num'].max()) + 1 if not existing.empty and 'match_num' in existing.columns else 100

    # Map tournament names from TNNS to our format
    tourney_name_map = {v[0].lower(): v for v in TOURNAMENT_META.values()}

    new_rows = []
    # Reverse lookup: Sackmann name → tournament key for date resolution
    name_to_key = {v[0].lower(): k for k, v in TOURNAMENT_META.items()}

    for m in matches:
        # Normalize names to Sackmann canonical form
        m['winner_name'] = _normalize_name(m['winner_name'])
        m['loser_name'] = _normalize_name(m['loser_name'])

        t_query = m.get('tournament', '').lower()
        meta = None
        for name, v in tourney_name_map.items():
            if t_query in name or name in t_query:
                meta = v
                break
        t_name = meta[0] if meta else m.get('tournament', 'Unknown')
        surface = meta[1] if meta else 'Hard'
        level = meta[2] if meta else 'I'
        t_num = meta[3] if meta else '9999'

        key = (t_name, m['winner_name'], m['loser_name'])
        if key in existing_keys:
            continue

        w = lookup(m['winner_name'], m.get('winner_ioc', ''))
        l = lookup(m['loser_name'], m.get('loser_ioc', ''))

        # Resolve tournament date from calendar, not scrape timestamp
        t_key = name_to_key.get(t_name.lower())
        tourney_date = _tournament_date(t_key, year) if t_key else int(datetime.now().strftime('%Y%m%d'))

        serve = m.get('serve_stats', {})
        row = {
            'tourney_id': f"{year}-{t_num}", 'tourney_name': t_name,
            'surface': surface, 'draw_size': 128 if m.get('round', 'Q') in _MAIN_DRAW_ROUNDS else 32,
            'tourney_level': level,
            'tourney_date': tourney_date,
            'match_num': max_match_num,
            'winner_id': w['id'], 'winner_seed': m.get('winner_seed', ''),
            'winner_entry': '', 'winner_name': m['winner_name'],
            'winner_hand': w['hand'], 'winner_ht': w['ht'],
            'winner_ioc': w['ioc'], 'winner_age': _compute_age(w['id'], tourney_date),
            'loser_id': l['id'], 'loser_seed': m.get('loser_seed', ''),
            'loser_entry': '', 'loser_name': m['loser_name'],
            'loser_hand': l['hand'], 'loser_ht': l['ht'],
            'loser_ioc': l['ioc'], 'loser_age': _compute_age(l['id'], tourney_date),
            'score': m['score'], 'best_of': 3, 'round': m.get('round', 'R128'),
            'minutes': m.get('minutes', ''),
            'w_ace': serve.get('w_ace', ''), 'w_df': serve.get('w_df', ''),
            'w_svpt': serve.get('w_svpt', ''), 'w_1stIn': serve.get('w_1stIn', ''),
            'w_1stWon': serve.get('w_1stWon', ''), 'w_2ndWon': serve.get('w_2ndWon', ''),
            'w_SvGms': serve.get('w_SvGms', ''),
            'w_bpSaved': serve.get('w_bpSaved', ''), 'w_bpFaced': serve.get('w_bpFaced', ''),
            'l_ace': serve.get('l_ace', ''), 'l_df': serve.get('l_df', ''),
            'l_svpt': serve.get('l_svpt', ''), 'l_1stIn': serve.get('l_1stIn', ''),
            'l_1stWon': serve.get('l_1stWon', ''), 'l_2ndWon': serve.get('l_2ndWon', ''),
            'l_SvGms': serve.get('l_SvGms', ''),
            'l_bpSaved': serve.get('l_bpSaved', ''), 'l_bpFaced': serve.get('l_bpFaced', ''),
            'winner_rank': _get_rank(w['id'])[0],
            'winner_rank_points': _get_rank(w['id'])[1],
            'loser_rank': _get_rank(l['id'])[0],
            'loser_rank_points': _get_rank(l['id'])[1],
        }
        new_rows.append(row)
        max_match_num += 1

    if not new_rows:
        print(f"  No new matches to merge (all already in CSV)")
        return 0

    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([existing, new_df], ignore_index=True)

    # Auto-assign seeds from draw data for known tournaments
    combined = _apply_draw_seeds(combined)

    combined.to_csv(csv_path, index=False)
    print(f"  Merged {len(new_rows)} matches with serve stats into {csv_path.name}")
    return len(new_rows)


def _apply_draw_seeds(df):
    """Fill missing seeds from known tournament draws (e.g., Miami 2026)."""
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from predict_miami import MIAMI_DRAW
        seed_lookup = {}
        for pos, seed, name in MIAMI_DRAW:
            if seed and name != 'BYE':
                seed_lookup[name.lower()] = float(seed)

        # Ensure seed columns are numeric
        df['winner_seed'] = pd.to_numeric(df['winner_seed'], errors='coerce')
        df['loser_seed'] = pd.to_numeric(df['loser_seed'], errors='coerce')

        miami = df['tourney_name'] == 'Miami Open'
        for idx, row in df[miami].iterrows():
            for side in ['winner', 'loser']:
                if pd.isna(row[f'{side}_seed']):
                    seed = seed_lookup.get(str(row[f'{side}_name']).lower())
                    if seed:
                        df.at[idx, f'{side}_seed'] = seed
    except ImportError:
        pass
    return df


# ═════════════════════════════════════════════
# TNNS Match Page Scraper
# ═════════════════════════════════════════════

TNNS_TOURNAMENT_IDS = {
    'Miami': 'vWHAf7B3YuaxueEC87KN',
}

# Known starting match IDs per tournament (Women's Singles)
# IDs increment by 2 for each match within a gender
TNNS_MATCH_ID_STARTS = {
    'vWHAf7B3YuaxueEC87KN': 69961132,  # Miami 2026 Women's R128 start
}


def _scrape_tnns_match(api_key, match_id, known_seeds=None):
    """Scrape a single TNNS match page for score and detailed stats.

    Returns a dict with player names, score, and serve/return stats,
    or None if the page doesn't contain a valid match.
    """
    import requests

    resp = requests.post(
        'https://api.firecrawl.dev/v1/scrape',
        headers={'Authorization': f'Bearer {api_key}',
                 'Content-Type': 'application/json'},
        json={
            'url': f'https://tnnslive.com/match/{match_id}',
            'formats': ['markdown'],
            'waitFor': 12000,
            'actions': [
                {'type': 'wait', 'milliseconds': 8000},
                {'type': 'scroll', 'direction': 'down', 'amount': 2000},
                {'type': 'wait', 'milliseconds': 3000},
            ],
        },
        timeout=120)

    if resp.status_code != 200:
        return None

    md = resp.json().get('data', {}).get('markdown', '')
    if 'Match time' not in md:
        return None

    return _parse_tnns_match_page(md, match_id, known_seeds=known_seeds)


_ROUND_TEXT_MAP = {
    'r128': 'R128', 'round of 128': 'R128', '1/128': 'R128',
    'r64':  'R64',  'round of 64':  'R64',  '1/64':  'R64',
    'r32':  'R32',  'round of 32':  'R32',  '1/32':  'R32',
    'r16':  'R16',  'round of 16':  'R16',  '1/16':  'R16',
    'quarter-final': 'QF', 'quarterfinal': 'QF', 'qf': 'QF',
    'semi-final': 'SF', 'semifinal': 'SF', 'sf': 'SF',
    'final': 'F',
}


def _extract_round_from_page(md):
    """Try to read the round directly from a TNNS match page.

    Only matches round text that appears as a standalone label (not inside
    navigation or round listings).  A line is considered a round label when
    it is short (≤60 chars) and the round text covers a significant portion
    of the line, reducing false positives from nav bars like
    "R128 | R64 | R32 | R16 | QF | SF | F".
    """
    for line in md.split('\n'):
        l = line.strip().lower()
        if not l or len(l) > 60:
            continue
        # Skip lines that look like navigation (multiple round codes)
        round_hits = sum(1 for p in _ROUND_TEXT_MAP if p in l)
        if round_hits > 1:
            continue
        for pattern, code in _ROUND_TEXT_MAP.items():
            if pattern in l:
                # Avoid false positives: "final" must not be part of "semi-final"
                if code == 'F' and ('semi' in l or 'quarter' in l):
                    continue
                return code
    return None


def _parse_tnns_match_page(md, match_id, known_seeds=None):
    """Parse a TNNS individual match page markdown into a match dict.

    Args:
        md: Markdown content from Firecrawl.
        match_id: TNNS match identifier.
        known_seeds: Optional dict {player_name_lower: seed_number} from draw data.
                     Used to reliably identify seed numbers 1-7 that overlap
                     with game scores.
    """
    if known_seeds is None:
        known_seeds = {}
    lines = md.split('\n')

    # Extract players: after "Match time:" line, look for flag+name pairs
    p1_name = p2_name = None
    p1_ioc = p2_ioc = ''
    score_nums = []
    match_time = ''
    page_says_retired = False
    phase = 'pre'

    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue

        # Check for retirement indicator anywhere on the page
        if 'Retired' in line or 'retired' in line:
            page_says_retired = True

        if 'Match time:' in line:
            m = re.search(r'Match time:\s*(?:Est\.\s*)?(\d+:\d+)', line)
            if m:
                parts = m.group(1).split(':')
                match_time = int(parts[0]) * 60 + int(parts[1])
            phase = 'players'
            continue

        if phase == 'players':
            # Flags
            flag_m = re.search(r'/flags/4x3/(\w+)\.svg', line)
            if flag_m:
                if not p1_ioc:
                    p1_ioc = flag_m.group(1).upper()
                elif not p2_ioc:
                    p2_ioc = flag_m.group(1).upper()
                continue

            # Skip entry tags and images
            if line in ('WC', 'Q', 'LL', 'SE', 'PR') or line.startswith('!['):
                continue

            # Player names (uppercase start, > 3 chars, not navigation)
            skip_words = {'Scores', 'Tournaments', 'Rankings', 'News', 'Videos',
                          'Widgets', 'Stats', 'Recap', 'Preview', 'TNNS', 'LIVE',
                          'Built by fans, for fans', 'Get the app', 'Butch Buchholz',
                          'Grandstand', 'Court 1', 'Court 2', 'Court 3', 'Court 4',
                          'Court 5', 'Court 6', 'Court 7', 'Stadium',
                          'Key Stats', 'Service', 'Return', 'Match', 'Set 1',
                          'Set 2', 'Set 3', 'Form', 'Odds', 'H2H & Bios',
                          'Points Won', 'Games Won', 'Players', 'Serve Freq.'}
            if line in skip_words:
                continue

            # Numbers between player names are seeds (e.g., "2" after Swiatek)
            # Always skip if > 7 (can't be a game score), or if player is
            # in known_seeds with that exact seed value
            if p1_name and not p2_name and re.match(r'^\d{1,2}$', line):
                num = int(line)
                if num > 7 or p1_name.lower() in known_seeds:
                    continue

            if re.match(r'^[A-Z]', line) and len(line) > 3 and not p1_name:
                p1_name = line
                continue
            if re.match(r'^[A-Z]', line) and len(line) > 3 and p1_name and not p2_name:
                p2_name = line
                phase = 'p2_seed'
                continue

        # After finding P2, skip their seed number before collecting scores.
        # Skip if > 7 (definitely a seed) or if player is in known_seeds.
        if phase == 'p2_seed':
            if re.match(r'^\d{1,2}$', line):
                num = int(line)
                is_known_seed = p2_name and p2_name.lower() in known_seeds
                if num > 7 or is_known_seed:
                    phase = 'scores'
                    continue
            phase = 'scores'
            # Fall through to scores processing

        if phase == 'scores':
            if re.match(r'^\d{1,2}$', line):
                score_nums.append(int(line))
            # Stop at time reference or stats section
            if 'hour' in line.lower() or 'day' in line or 'minute' in line.lower() or 'Key Stats' in line:
                phase = 'stats'
                break

    if not p1_name or not p2_name or len(score_nums) < 4:
        return None

    # Build score from interleaved nums: p1_s1, p2_s1, p1_s2, p2_s2, ...
    #
    # TNNS renders tiebreak scores as a superscript on the TB loser's 6,
    # which Firecrawl converts to a separate number. This makes sequences
    # like [6, 4, 7] ambiguous: regular 6-4 + start of next set, OR
    # tiebreak 6-7(4). A backtracking parser tries both interpretations
    # and picks the one that produces a valid tennis match.

    def _parse_sets(nums, idx, sets, p1w, p2w):
        """Recursive parser: returns list of (sets, p1_won, p2_won, consumed)."""
        # Stop: one player won 2 sets or 3 sets played
        if p1w == 2 or p2w == 2 or len(sets) >= 3:
            return [(list(sets), p1w, p2w, idx)]
        if idx >= len(nums) - 1:
            return [(list(sets), p1w, p2w, idx)]

        s1, s2 = nums[idx], nums[idx + 1]
        if s1 > 13 or s2 > 13:
            return [(list(sets), p1w, p2w, idx)]

        results = []

        # Option A: TB where P1 has 6, superscript TB score, P2 has 7
        # Pattern: 6, <tb_score>, 7
        if s1 == 6 and idx + 2 < len(nums) and nums[idx + 2] == 7:
            tb = s2
            results.extend(_parse_sets(
                nums, idx + 3, sets + [f"6-7({tb})"], p1w, p2w + 1))

        # Option B: TB where P1 has 7, P2 has 6, then superscript TB score
        # Pattern: 7, 6, <tb_score>
        if s1 == 7 and s2 == 6 and idx + 2 < len(nums):
            tb = nums[idx + 2]
            if tb <= 13:
                results.extend(_parse_sets(
                    nums, idx + 3, sets + [f"7-6({tb})"], p1w + 1, p2w))

        # Option C: Regular set (no tiebreak)
        # At least one player must have 6+ games for a valid completed set
        # (prevents seed numbers like 2, 3 being parsed as set scores)
        if s1 <= 7 and s2 <= 7 and s1 != s2 and max(s1, s2) >= 6:
            if s1 > s2:
                results.extend(_parse_sets(
                    nums, idx + 2, sets + [f"{s1}-{s2}"], p1w + 1, p2w))
            else:
                results.extend(_parse_sets(
                    nums, idx + 2, sets + [f"{s1}-{s2}"], p1w, p2w + 1))

        if not results:
            return [(list(sets), p1w, p2w, idx)]
        return results

    all_parses = _parse_sets(score_nums, 0, [], 0, 0)

    # Pick the best parse: prefer one player winning 2 sets, then most
    # numbers consumed (uses more of the available data)
    def _score_parse(p):
        sets_list, p1w, p2w, consumed = p
        has_winner = 1 if (p1w == 2 or p2w == 2) else 0
        return (has_winner, consumed, len(sets_list))

    all_parses.sort(key=_score_parse, reverse=True)
    best = all_parses[0]
    sets, p1_sets_won, p2_sets_won, _ = best

    if not sets:
        return None

    # Detect retirement from explicit page indicator
    is_retirement = page_says_retired

    # Determine winner
    winner_was_p1 = p1_sets_won > p2_sets_won
    if winner_was_p1:
        winner, loser = p1_name, p2_name
        w_ioc, l_ioc = p1_ioc, p2_ioc
        score = ' '.join(sets)
    else:
        winner, loser = p2_name, p1_name
        w_ioc, l_ioc = p2_ioc, p1_ioc
        score = ' '.join(_flip_set(s) for s in sets)

    if is_retirement:
        score += ' RET'

    # Parse serve/return stats
    serve_stats = {}
    if 'Aces' in md or '1st Serve' in md:
        stats_start = md.find('Key Stats')
        if stats_start < 0:
            stats_start = md.find('Dominance')
        if stats_start >= 0:
            stats_section = md[stats_start:]
            raw = _parse_match_stats(stats_section)

            # Stats are in page order (p1 first, p2 second)
            # If winner was p2, swap w_/l_ prefixes
            if not winner_was_p1:
                swapped = {}
                for k, v in raw.items():
                    if k.startswith('w_'):
                        swapped['l_' + k[2:]] = v
                    elif k.startswith('l_'):
                        swapped['w_' + k[2:]] = v
                    else:
                        swapped[k] = v
                raw = swapped

            serve_stats = _extract_serve_stats(raw)

    # Detect round: draw lookup (structural) > page text (fragile) > fallback
    draw_round = None
    if _detect_round is not None:
        draw_round = _detect_round(winner, loser)
    page_round = _extract_round_from_page(md)
    detected_round = draw_round or page_round

    if detected_round is None:
        print(f"    WARNING: Could not detect round for {winner} vs {loser}, defaulting to R128")

    return {
        'winner_name': winner,
        'loser_name': loser,
        'winner_ioc': w_ioc,
        'loser_ioc': l_ioc,
        'score': score,
        'round': detected_round or 'R128',
        'minutes': match_time,
        'serve_stats': serve_stats,
        '_match_id': match_id,
        '_winner_was_p1': winner_was_p1,
    }


def _scrape_tnns_completed(api_key, tournament_id):
    """Scrape the TNNS completed matches page for a tournament.

    Returns list of (p1_name, p2_name, score_text) for Women's Singles matches.
    """
    import requests

    url = f'https://tnnslive.com/tournament/{tournament_id}?content=completed'
    print(f"  Fetching completed matches from {url}...")

    import time as _t
    md = ''
    for attempt in range(3):
        if attempt > 0:
            print(f"  Retry {attempt}/2...")
            _t.sleep(5)
        resp = requests.post(
            'https://api.firecrawl.dev/v1/scrape',
            headers={'Authorization': f'Bearer {api_key}',
                     'Content-Type': 'application/json'},
            json={
                'url': url,
                'formats': ['markdown'],
                'waitFor': 15000,
                'actions': [
                    {'type': 'wait', 'milliseconds': 8000},
                    {'type': 'scroll', 'direction': 'down', 'amount': 3000},
                    {'type': 'wait', 'milliseconds': 3000},
                    {'type': 'scroll', 'direction': 'down', 'amount': 3000},
                    {'type': 'wait', 'milliseconds': 2000},
                ],
            },
            timeout=150)
        if resp.status_code == 200:
            md = resp.json().get('data', {}).get('markdown', '')
            break
        print(f"  Attempt {attempt+1} failed: {resp.status_code}")

    if not md:
        print(f"  Failed after 3 attempts")
        return []
    if not md:
        return []

    # Parse Women's Singles main-draw matches from the markdown
    matches = []
    in_women_main = False
    lines = md.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if "Women's Singles" in line:
            # Main draw sections: "Women's Singles - R128", "- R64", etc.
            # Qualifying sections: "- Qualification round 1", "- Q"
            is_qual = ('Qualif' in line or '- Q' in line.split('Singles')[1]
                       if 'Singles' in line else False)
            in_women_main = not is_qual
        elif "Men's Singles" in line or "Doubles" in line:
            in_women_main = False
        if in_women_main and 'flag-icon-css' in line:
            match = _try_parse_match(lines, i, 'Miami')
            if match:
                matches.append(match)
                i = match.get('_end_idx', i + 1)
                continue
        i += 1

    return matches


def scrape_tnns(engine, tournament_name, year=2026):
    """Full TNNS scraping pipeline: discover new matches, fetch stats, merge.

    Usage:
        python update.py --tnns Miami
    """
    import time as _time

    api_key = os.environ.get('FIRECRAWL_API_KEY')
    if not api_key:
        print("  ERROR: Set FIRECRAWL_API_KEY")
        return

    tournament_id = TNNS_TOURNAMENT_IDS.get(tournament_name)
    if not tournament_id:
        print(f"  ERROR: Unknown tournament '{tournament_name}'")
        print(f"  Known: {list(TNNS_TOURNAMENT_IDS.keys())}")
        return

    print(f"\n── TNNS SCRAPER: {tournament_name} ──")

    # Step 1: Get completed matches from tournament page (1 credit)
    completed = _scrape_tnns_completed(api_key, tournament_id)
    print(f"  Found {len(completed)} completed Women's Singles matches")

    if not completed:
        return

    # Step 2: Check which matches are already in CSV
    csv_path = DATA_DIR / f'wta_matches_{year}.csv'
    existing = pd.read_csv(csv_path, low_memory=False) if csv_path.exists() else pd.DataFrame()
    existing_keys = set()
    if not existing.empty and 'winner_name' in existing.columns:
        for _, r in existing.iterrows():
            existing_keys.add((
                str(r.get('winner_name', '')).lower(),
                str(r.get('loser_name', '')).lower(),
            ))

    # Build WTA player name set for validation
    wta_names = set()
    name_to_id = build_name_to_id(engine)
    for name in name_to_id:
        wta_names.add(name.lower())
        # Also add last name for fuzzy matching
        wta_names.add(name.split()[-1].lower())

    new_matches = []
    for m in completed:
        key = (m['winner_name'].lower(), m['loser_name'].lower())
        if key in existing_keys:
            continue
        # Validate at least one player is a known WTA player
        w_last = m['winner_name'].split()[-1].lower()
        l_last = m['loser_name'].split()[-1].lower()
        if w_last not in wta_names and l_last not in wta_names and \
           m['winner_name'].lower() not in wta_names and m['loser_name'].lower() not in wta_names:
            continue  # skip non-WTA matches (likely ATP)
        new_matches.append(m)

    print(f"  New matches not in CSV: {len(new_matches)}")
    if not new_matches:
        print("  Everything up to date!")
        return

    for m in new_matches:
        print(f"    {m['winner_name']} d. {m['loser_name']}  {m['score']}")

    # Step 3: Find TNNS match IDs for new matches by probing sequential IDs
    # Load last known match ID from cache
    id_cache_path = LIVE_DIR / f'tnns_match_ids_{tournament_id}.json'
    known_ids = {}
    if id_cache_path.exists():
        try:
            known_ids = json.loads(id_cache_path.read_text())
        except json.JSONDecodeError:
            known_ids = {}

    start_id = TNNS_MATCH_ID_STARTS.get(tournament_id, 69961132)
    if known_ids:
        # Start probing from the highest known ID + 2
        start_id = max(int(v) for v in known_ids.values()) + 2

    print(f"\n  Probing TNNS match IDs starting from {start_id}...")

    # Build a set of names we're looking for
    needed = {}
    for m in new_matches:
        # Use last name for matching (more reliable across name formats)
        w_last = m['winner_name'].split()[-1].lower()
        l_last = m['loser_name'].split()[-1].lower()
        needed[frozenset([w_last, l_last])] = m

    matched_ids = {}
    miss_count = 0
    probe_id = start_id

    while needed and miss_count < 20:
        result = _scrape_tnns_match(api_key, probe_id)
        if result:
            miss_count = 0
            # Check if this match is one we need
            w_last = result['winner_name'].split()[-1].lower()
            l_last = result['loser_name'].split()[-1].lower()
            key = frozenset([w_last, l_last])
            if key in needed:
                print(f"    ID {probe_id}: {result['winner_name']} d. {result['loser_name']} ✓")
                matched_ids[probe_id] = result
                known_ids[f"{result['winner_name']} d. {result['loser_name']}"] = probe_id
                del needed[key]
            else:
                print(f"    ID {probe_id}: {result['winner_name']} d. {result['loser_name']} (not needed)")
        else:
            miss_count += 1

        probe_id += 2
        if needed:
            _time.sleep(1)

    # Save ID cache
    LIVE_DIR.mkdir(exist_ok=True)
    id_cache_path.write_text(json.dumps(known_ids, indent=2))

    if not matched_ids:
        print("  Could not find match IDs for new matches")
        return

    # Step 4: Merge into CSV
    print(f"\n  Merging {len(matched_ids)} matches with full stats...")
    matches_to_merge = list(matched_ids.values())

    # Map tournament to our format
    meta = TOURNAMENT_META.get(f'WTA{tournament_name}')
    if not meta:
        # Try case-insensitive
        for k, v in TOURNAMENT_META.items():
            if tournament_name.lower() in k.lower():
                meta = v
                break
    if not meta:
        print(f"  WARNING: Unknown tournament metadata for {tournament_name}")
        meta = (tournament_name, 'Hard', 'PM', '9999')

    for m in matches_to_merge:
        m['tournament'] = meta[0]

    merged = merge_live_scores(engine, matches_to_merge, year)
    print(f"\n  Done: {merged} new matches merged into wta_matches_{year}.csv")
    log_scrape('tnns', tournament_name, merged)


def scrape_tnns_matches(engine, match_refs, tournament='Miami', year=2026):
    """Scrape specific TNNS match pages by URL or ID, then merge into CSV.

    Usage:
        python update.py --tnns-match https://tnnslive.com/match/69961140 69961136
    """
    import time as _time

    api_key = os.environ.get('FIRECRAWL_API_KEY')
    if not api_key:
        print("  ERROR: Set FIRECRAWL_API_KEY")
        return

    # Extract match IDs from URLs or raw IDs
    match_ids = []
    for ref in match_refs:
        m = re.search(r'(\d{7,})', ref)
        if m:
            match_ids.append(int(m.group(1)))
        else:
            print(f"  WARNING: Can't parse match ID from '{ref}'")

    if not match_ids:
        return

    # Resolve tournament name from TOURNAMENT_META
    t_name = tournament
    for key, meta in TOURNAMENT_META.items():
        if tournament.lower() in key.lower() or tournament.lower() in meta[0].lower():
            t_name = meta[0]
            break

    # Build known seeds from draw data for reliable seed detection
    known_seeds = {}
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from predict_miami import MIAMI_DRAW
        for pos, seed, name in MIAMI_DRAW:
            if seed and name != 'BYE':
                known_seeds[name.lower()] = seed
        print(f"  Loaded {len(known_seeds)} seeds from Miami draw")
    except ImportError:
        pass

    print(f"\n── TNNS MATCH SCRAPER ({t_name}) ──")
    print(f"  Scraping {len(match_ids)} match(es)...")

    results = []
    for i, mid in enumerate(match_ids):
        print(f"\n  [{i+1}/{len(match_ids)}] Match ID {mid}")
        result = _scrape_tnns_match(api_key, mid, known_seeds=known_seeds)
        if result:
            result['tournament'] = t_name
            print(f"    {result['winner_name']} d. {result['loser_name']}  "
                  f"{result['score']}  round={result['round']}")
            stats = result.get('serve_stats', {})
            if stats:
                print(f"    Stats: aces {stats.get('w_ace','?')}/{stats.get('l_ace','?')}, "
                      f"df {stats.get('w_df','?')}/{stats.get('l_df','?')}")
            results.append(result)
        else:
            print(f"    No match data found")

        if i < len(match_ids) - 1:
            _time.sleep(2)

    if not results:
        print("\n  No matches scraped successfully")
        return

    # Merge into CSV
    merged = merge_live_scores(engine, results, year)
    print(f"\n  Done: {merged} new matches merged into wta_matches_{year}.csv")
    log_scrape('tnns_match', f"{len(results)} matches", merged)


# ═════════════════════════════════════════════
# Post-scrape verification
# ═════════════════════════════════════════════

def verify_recent_matches(year=2026, tournament=None):
    """Check recently added matches for data quality issues.

    Prints warnings for:
    - Missing serve stats (w_ace is empty)
    - Missing player ages
    - Missing player IDs
    - Invalid score format (e.g., too few sets, impossible scores)
    - Missing tiebreak detail (7-6 without parenthetical)

    Returns list of issue dicts for programmatic use.
    """
    df = pd.read_csv(DATA_DIR / f'wta_matches_{year}.csv', low_memory=False)

    if tournament:
        df = df[df['tourney_name'].str.contains(tournament, case=False, na=False)]

    issues = []

    for idx, row in df.iterrows():
        match_label = f"{row.get('winner_name', '?')} d. {row.get('loser_name', '?')} ({row.get('tourney_name', '?')} {row.get('round', '?')})"

        # Missing serve stats
        if pd.isna(row.get('w_ace')) or row.get('w_ace') == '':
            issues.append({'match': match_label, 'issue': 'missing serve stats', 'row': idx})

        # Missing ages
        for side in ['winner', 'loser']:
            if pd.isna(row.get(f'{side}_age')) or row.get(f'{side}_age') == '':
                issues.append({'match': match_label, 'issue': f'missing {side}_age', 'row': idx})

        # Missing player IDs
        for side in ['winner', 'loser']:
            if pd.isna(row.get(f'{side}_id')) or row.get(f'{side}_id') == '':
                issues.append({'match': match_label, 'issue': f'missing {side}_id', 'row': idx})

        # Score validation
        score = str(row.get('score', ''))
        if score and score != 'nan':
            import re as _re
            sets = _re.findall(r'(\d+)-(\d+)', score)
            if not sets:
                issues.append({'match': match_label, 'issue': f'unparseable score: {score}', 'row': idx})
            else:
                w_sets = sum(1 for a, b in sets if int(a) > int(b))
                l_sets = sum(1 for a, b in sets if int(b) > int(a))
                if w_sets < 2:
                    issues.append({'match': match_label, 'issue': f'winner did not win 2 sets: {score}', 'row': idx})
                for a, b in sets:
                    a, b = int(a), int(b)
                    if a == 7 and b == 6 and f'7-6(' not in score:
                        issues.append({'match': match_label, 'issue': f'missing tiebreak detail in {score}', 'row': idx})
                        break
                    if a == 6 and b == 7 and f'6-7(' not in score:
                        issues.append({'match': match_label, 'issue': f'missing tiebreak detail in {score}', 'row': idx})
                        break

    # Print summary
    if issues:
        print(f"\n── VERIFICATION: {len(issues)} issue(s) found ──")
        by_type = {}
        for i in issues:
            by_type.setdefault(i['issue'], []).append(i['match'])
        for issue_type, matches in by_type.items():
            print(f"\n  {issue_type} ({len(matches)}):")
            for m in matches[:5]:
                print(f"    - {m}")
            if len(matches) > 5:
                print(f"    ... and {len(matches) - 5} more")
    else:
        print(f"\n── VERIFICATION: all matches OK ──")

    return issues


# ═════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='WomensTennisTalk Data Update')
    parser.add_argument('--rankings', action='store_true',
                        help='Scrape live rankings (1 credit)')
    parser.add_argument('--tournament', type=str,
                        help='Scrape specific tournament (e.g., WTAMiami)')
    parser.add_argument('--discover', action='store_true',
                        help='Discover current tournaments (1 credit)')
    parser.add_argument('--merge', action='store_true',
                        help='Merge cached JSON into CSVs (free)')
    parser.add_argument('--report', action='store_true',
                        help='Weekly report (free)')
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--date', default=datetime.now().strftime('%Y-%m-%d'))
    parser.add_argument('--force', action='store_true',
                        help='Re-scrape even if cached')
    parser.add_argument('--live-scores', action='store_true',
                        help='Scrape live scores + detailed stats from TNNSLIVE')
    parser.add_argument('--live-tournament', type=str, default=None,
                        help='Filter live scores by tournament (e.g., Miami)')
    parser.add_argument('--tnns', type=str, default=None,
                        help='Scrape via TNNS match pages (e.g., Miami)')
    parser.add_argument('--tnns-match', type=str, nargs='+', default=None,
                        help='Scrape specific TNNS match URLs/IDs and merge')
    parser.add_argument('--verify', action='store_true',
                        help='Verify data quality for recent matches (free)')
    args = parser.parse_args()

    if not args.report and not args.merge and not os.environ.get('FIRECRAWL_API_KEY'):
        print("ERROR: Set FIRECRAWL_API_KEY environment variable")
        print("  export FIRECRAWL_API_KEY=fc-...")
        sys.exit(1)

    print(f"WomensTennisTalk Update — {args.date}")
    print(f"{'═' * 50}")

    engine = WTAStatsEngine(verbose=True)

    if args.report:
        engine.print_no1_leaderboard(args.date)
        engine.print_report(args.date)
        return

    if args.merge:
        merge_all(engine, args.year)
        return

    if args.rankings:
        scrape_rankings(engine)
        return

    if args.tournament:
        print(f"\n── {args.tournament} ──")
        scrape_tournament(engine, args.tournament, args.year, args.force)
        merge_tournament(engine, args.tournament, args.year)
        return

    if args.verify:
        verify_recent_matches(args.year, args.live_tournament)
        return

    if args.tnns_match:
        scrape_tnns_matches(engine, args.tnns_match,
                            tournament=args.live_tournament or 'Miami',
                            year=args.year)
        verify_recent_matches(args.year, args.live_tournament or 'Miami')
        return

    if args.tnns:
        scrape_tnns(engine, args.tnns, args.year)
        return

    if args.live_scores:
        matches = scrape_live_scores(engine, args.live_tournament, args.year)
        if matches:
            merged = merge_live_scores(engine, matches, args.year)
            print(f"\n  Summary: {len(matches)} matches scraped, {merged} new matches merged")
        return

    if args.discover:
        keys = engine.discover_wta_tournaments(args.year)
        print(f"  Current tournaments: {keys}")
        return

    # Default: full update
    scrape_rankings(engine)
    discover_and_scrape(engine, args.year, args.force)
    merge_all(engine, args.year)
    engine.print_no1_leaderboard(args.date)
    engine.print_report(args.date)

    print(f"\n{'═' * 50}")
    print("Update complete.")


if __name__ == '__main__':
    main()
