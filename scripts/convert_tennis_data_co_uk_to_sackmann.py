#!/usr/bin/env python3
"""Convert tennis-data.co.uk WTA data to Jeff Sackmann's format.

Reads from data/odds/wta_2020_2026_combined.csv and writes
per-year files in data/wta_matches_YYYY.csv matching the Sackmann schema.

Usage:
    python scripts/convert_tennis_data_co_uk_to_sackmann.py [--years 2025 2026]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SOURCE_FILE = DATA_DIR / "odds" / "wta_2020_2026_combined.csv"

# ── Sackmann output columns (exact order) ──────────────────────────────────
SACKMANN_COLS = [
    "tourney_id", "tourney_name", "surface", "draw_size", "tourney_level",
    "tourney_date", "match_num",
    "winner_id", "winner_seed", "winner_entry", "winner_name",
    "winner_hand", "winner_ht", "winner_ioc", "winner_age",
    "loser_id", "loser_seed", "loser_entry", "loser_name",
    "loser_hand", "loser_ht", "loser_ioc", "loser_age",
    "score", "best_of", "round", "minutes",
    "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
    "w_SvGms", "w_bpSaved", "w_bpFaced",
    "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
    "l_SvGms", "l_bpSaved", "l_bpFaced",
    "winner_rank", "winner_rank_points", "loser_rank", "loser_rank_points",
]

# ── Tournament name mapping: tennis-data.co.uk -> Sackmann tourney_name ──
TOURNEY_NAME_MAP = {
    "ASB Classic": "Auckland",
    "ATX Open": "Austin",
    "Abu Dhabi WTA Women's Tennis Open": "Abu Dhabi",
    "Adelaide International": "Adelaide",
    "Australian Open": "Australian Open",
    "BNP Paribas Open": "Indian Wells",
    "Bad Homburg Open": "Bad Homburg",
    "Brisbane International": "Brisbane",
    "Canadian Open": "Toronto",
    "Charleston Open": "Charleston",
    "Chennai Open": "Chennai",
    "China Open": "Beijing",
    "Citi Open": "Washington",
    "Copa Colsanitas": "Bogota",
    "Dubai Duty Free Tennis Championships": "Dubai",
    "Eastbourne Open": "Eastbourne",
    "French Open": "Roland Garros",
    "German Open": "Berlin",
    "Guadalajara Open": "Guadalajara",
    "Guangzhou Open": "Guangzhou",
    "Hamburg Open": "Hamburg",
    "Hobart International": "Hobart",
    "Hong Kong Tennis Open": "Hong Kong",
    "Iasi Open": "Iasi",
    "Internationaux de Strasbourg": "Strasbourg",
    "Internazionali BNL d'Italia": "Rome",
    "Japan Open": "Osaka",
    "Jiangxi Open": "Jiujiang",
    "Korea Open": "Seoul",
    "Ladies Linz Open": "Linz",
    "Merida Open": "Merida",
    "Miami Open": "Miami",
    "Monterrey Open": "Monterrey",
    "Morocco Open": "Rabat",
    "Mutua Madrid Open": "Madrid",
    "Ningbo Open": "Ningbo",
    "Nottingham Open": "Nottingham",
    "Open de Rouen": "Rouen",
    "Porsche Tennis Grand Prix": "Stuttgart",
    "Prague Open": "Prague",
    "Qatar Open": "Doha",
    "Queen's Club Championships": "Queens Club",
    "Rosmalen Grass Court Championships": "s Hertogenbosch",
    "SP Open": "Sao Paulo",
    "Singapore Open": "Singapore",
    "Tennis in the Land": "Cleveland",
    "Toray Pan Pacific Open Tennis Tournament": "Tokyo",
    "Transylvania Open": "Cluj-Napoca",
    "US Open": "Us Open",
    "WTA Finals": "Riyadh Finals",
    "Western & Southern Financial Group Women's Open": "Cincinnati",
    "Wimbledon": "Wimbledon",
    "Wuhan Open": "Wuhan",
}

# ── Sackmann tourney_num (suffix after YYYY-) for known names ──────────────
TOURNEY_NUM_MAP = {
    "Abu Dhabi": "2088",
    "Adelaide": "2014",
    "Auckland": "1049",
    "Austin": "2082",
    "Australian Open": "580",
    "Bad Homburg": "2017",
    "Beijing": "1020",
    "Berlin": "2012",
    "Birmingham": "1052",
    "Bogota": "894",
    "Brisbane": "800",
    "Budapest": "2036",
    "Charleston": "804",
    "Chennai": "2078",
    "Cincinnati": "1017",
    "Cleveland": "2040",
    "Cluj-Napoca": "2050",
    "Doha": "1003",
    "Dubai": "718",
    "Eastbourne": "710",
    "Guangzhou": "1023",
    "Guadalajara": "2075",
    "Hamburg": "2042",
    "Hobart": "1050",
    "Hong Kong": "1074",
    "Hua Hin": "1096",
    "Iasi": "2063",
    "Indian Wells": "609",
    "Jiujiang": "1077",
    "Linz": "528",
    "Madrid": "1038",
    "Merida": "2085",
    "Miami": "902",
    "Monastir": "2072",
    "Monterrey": "1039",
    "Ningbo": "2092",
    "Nottingham": "1080",
    "Osaka": "405",
    "Palermo": "466",
    "Prague": "1082",
    "Queens Club": "2095",
    "Rabat": "1005",
    "Riyadh Finals": "808",
    "Roland Garros": "520",
    "Rome": "709",
    "Rouen": "2066",
    "San Diego": "2074",
    "Sao Paulo": "2096",
    "Seoul": "1024",
    "Singapore": "2097",
    "Strasbourg": "406",
    "Stuttgart": "1051",
    "Tokyo": "1056",
    "Toronto": "806",
    "United Cup": "9900",
    "Us Open": "560",
    "Washington": "1045",
    "Wimbledon": "540",
    "Wuhan": "1075",
    "s Hertogenbosch": "822",
}

# ── Manual name overrides: tennis-data.co.uk name -> Sackmann name ────────
# For players whose tennis-data.co.uk name format doesn't match the automated
# lookup (different first name, missing from player file, etc.)
MANUAL_NAME_OVERRIDES = {
    "Osorio M.":              ("Camila Osorio", 215785, "R", None, "COL"),
    "McNally C.":             ("Caty McNally", 220463, "R", 170.0, "USA"),
    "Fernandez L.A.":         ("Leylah Fernandez", 220367, "L", 168.0, "CAN"),
    "Bolsova Zadoinov A.":    ("Aliona Bolsova", 214345, "R", 181.0, "ESP"),
    "Van den Broek I.L.":     ("Isabelle Van den Broek", None, "R", None, "NED"),
    "Geerlings Martinez A.":  ("Ane Geerlings Martinez", None, "R", None, "ESP"),
    "Wong Hong Yi C.":        ("Celine Wong Hong Yi", None, "R", None, "HKG"),
    "Sobolieva A.":           ("Anastasiia Sobolieva", None, "R", None, "UKR"),
    "Mediorreal A.V.":        ("Ana Valentina Mediorreal", None, "R", None, "VEN"),
    "Torres Murcia M.C.":     ("Maria Camila Torres Murcia", None, "R", None, "COL"),
    "Sanchez Uribe M.J.":     ("Maria Jose Sanchez Uribe", None, "R", None, "COL"),
    "Wuerth T.":              ("Tatiana Wuerth", None, "R", None, "GER"),
    "Grant T.C.":             ("Taylah Claire Grant", None, "R", None, "AUS"),
    "Maristany G.":           ("Guiomar Maristany", None, "R", None, "ESP"),
    "Nugroho P.M.":           ("Priska Madelyn Nugroho", None, "R", None, "INA"),
    "Barros V.L.":            ("Victoria Lara Barros", None, "R", None, "BRA"),
    "Leme Da Silva N.V.":     ("Nathalia Vaz Leme Da Silva", None, "R", None, "BRA"),
    "Popa G.S.":              ("Giulia Sara Popa", None, "R", None, "ROU"),
    "Rogers A.S.":            ("Abigail Selena Rogers", None, "R", None, "USA"),
    "Sanchez A.S.":           ("Ana Sofia Sanchez", None, "R", None, "MEX"),
}

# ── Tier -> tourney_level mapping ──────────────────────────────────────────
TIER_LEVEL_MAP = {
    "Grand Slam": "G",
    "WTA1000": "PM",
    "WTA500": "P",
    "WTA250": "I",
    "Tour Championships": "F",
    "International": "I",
    "Premier": "P",
    "Premier Mandatory": "PM",
    "Premier 5": "PM",
}

# ── Draw sizes by tier ────────────────────────────────────────────────────
TIER_DRAW_SIZE = {
    "G": 128,
    "PM": 64,   # default; some are 128
    "P": 32,    # default; some are 64
    "I": 32,
    "F": 8,
}

# Grand Slams and big PM events get 128
DRAW_128_TOURNEYS = {
    "Australian Open", "Roland Garros", "Wimbledon", "Us Open",
    "Indian Wells", "Miami", "Madrid", "Rome", "Beijing", "Wuhan",
}

# PM/P events with draw 64
DRAW_64_TOURNEYS = {
    "Brisbane", "Doha", "Dubai", "Cincinnati", "Toronto",
    "Charleston",
}

# ── Round mapping ─────────────────────────────────────────────────────────
ROUND_MAP = {
    "1st Round": "R32",
    "2nd Round": "R16",
    "3rd Round": "QF",   # default, overridden for slams/large draws
    "4th Round": "R16",  # only in slams
    "Quarterfinals": "QF",
    "Semifinals": "SF",
    "The Final": "F",
    "Round Robin": "RR",
}

# For Grand Slams (128 draw):  1st=R128, 2nd=R64, 3rd=R32, 4th=R16, QF, SF, F
ROUND_MAP_128 = {
    "1st Round": "R128",
    "2nd Round": "R64",
    "3rd Round": "R32",
    "4th Round": "R16",
    "Quarterfinals": "QF",
    "Semifinals": "SF",
    "The Final": "F",
    "Round Robin": "RR",
}

# For 64-draw events: 1st=R64, 2nd=R32, 3rd=R16, QF, SF, F
ROUND_MAP_64 = {
    "1st Round": "R64",
    "2nd Round": "R32",
    "3rd Round": "R16",
    "4th Round": "R16",
    "Quarterfinals": "QF",
    "Semifinals": "SF",
    "The Final": "F",
    "Round Robin": "RR",
}


def _convert_name_to_sackmann(td_name: str) -> str:
    """Convert 'Last F.' or 'Last-Name F.' to 'First Last' as best we can.

    tennis-data.co.uk uses format like 'Swiatek I.' -> we need 'Iga Swiatek'.
    Since we cannot reliably recover the full first name from an initial,
    we use the player lookup table built from the Sackmann player file and
    recent match data. If no match is found, we store 'F. Last'.
    """
    # This is handled by the lookup mechanism in convert(), not here.
    return td_name


def _build_player_lookup(data_dir: Path) -> dict:
    """Build a mapping from 'Last I.' -> Sackmann full name.

    Uses wta_players.csv and recent match files to build a mapping
    from the tennis-data.co.uk name format (e.g., 'Swiatek I.') to
    the Sackmann full name format (e.g., 'Iga Swiatek').

    Also generates alternate keys to handle multi-initial names used by
    tennis-data.co.uk, e.g.:
      - 'Wang Xin.'  for 'Xinyu Wang' (partial first name as initial)
      - 'Wang Xiy.'  for 'Xiyu Wang'
      - 'Tig P.M.'   for 'Patricia Maria Tig' (multiple first-name initials)
      - 'Rodionova Ar.' for 'Arina Rodionova' (two-char abbreviation)
      - 'Fernandez L.A.' for 'Leylah Annie Fernandez' (middle initial)
    """
    lookup = {}  # 'Last I.' -> ('Full Name', player_id, hand, ht, ioc)

    def _add_entry(td_key, full_name, pid, hand, ht, ioc):
        """Add an entry, preferring the most recent player_id."""
        if td_key not in lookup or (pid and pid > lookup[td_key][1]):
            lookup[td_key] = (full_name, pid, hand, ht, ioc)

    def _generate_keys(first_name, last_name):
        """Generate all possible tennis-data.co.uk key variants for a player.

        Returns a list of keys like:
          'Last F.'         - standard single initial
          'Last Fi.'        - two-char abbreviation (e.g., Ar. for Arina)
          'Last Fir.'       - three-char abbreviation (e.g., Xin. for Xinyu)
          'Last F.M.'       - first + middle initials for multi-word first names
          'Last F.M.L.'     - first + middle + additional initials
        """
        keys = []
        first_parts = first_name.split()

        # Standard single initial: 'Last F.'
        keys.append(f"{last_name} {first_parts[0][0]}.")

        # Multi-char abbreviations of first name (2 and 3 chars)
        # Handles: 'Rodionova Ar.' for Arina, 'Wang Xin.' for Xinyu
        if len(first_parts[0]) >= 2:
            keys.append(f"{last_name} {first_parts[0][:2]}.")
        if len(first_parts[0]) >= 3:
            keys.append(f"{last_name} {first_parts[0][:3]}.")

        # Multi-word first names: generate initial combinations
        # 'Patricia Maria' -> 'Tig P.M.'
        # 'Leylah Annie' -> 'Fernandez L.A.'
        # 'Elena Gabriela' -> 'Ruse E.G.'
        # 'Xin Yu' -> 'Wang X.Y.' (for space-separated Chinese names)
        if len(first_parts) > 1:
            initials = ".".join(p[0] for p in first_parts) + "."
            keys.append(f"{last_name} {initials}")

        return keys

    # Load player file
    player_path = data_dir / "wta_players.csv"
    if player_path.exists():
        players = pd.read_csv(player_path, low_memory=False)
        for _, p in players.iterrows():
            first = str(p.get("name_first", "")).strip()
            last = str(p.get("name_last", "")).strip()
            if first == "nan" or last == "nan" or not first or not last:
                continue
            full_name = f"{first} {last}"
            pid = p.get("player_id", "")
            hand = p.get("hand", "")
            ht = p.get("height", "")
            ioc = p.get("ioc", "")
            for key in _generate_keys(first, last):
                _add_entry(key, full_name, pid, hand, ht, ioc)

    # Also build from recent match files for names not in player file
    for year in range(2020, 2025):
        match_path = data_dir / f"wta_matches_{year}.csv"
        if not match_path.exists():
            continue
        df = pd.read_csv(match_path, low_memory=False)
        for prefix in ["winner", "loser"]:
            for _, row in df[[f"{prefix}_id", f"{prefix}_name",
                              f"{prefix}_hand", f"{prefix}_ht",
                              f"{prefix}_ioc"]].drop_duplicates().iterrows():
                full_name = str(row[f"{prefix}_name"]).strip()
                if full_name == "nan" or not full_name:
                    continue
                parts = full_name.split()
                if len(parts) < 2:
                    continue
                first = parts[0]
                last = " ".join(parts[1:])
                pid = row.get(f"{prefix}_id", "")
                hand = row.get(f"{prefix}_hand", "")
                ht = row.get(f"{prefix}_ht", "")
                ioc = row.get(f"{prefix}_ioc", "")
                for key in _generate_keys(first, last):
                    lookup[key] = (full_name, pid, hand, ht, ioc)

    return lookup


def _build_score(row) -> str:
    """Build Sackmann-format score string from set scores.

    E.g., '6-3 6-4' or '6-3 4-6 7-6(5)' or 'W/O' for walkovers.
    """
    if str(row.get("Comment", "")).strip().lower() == "walkover":
        return "W/O"

    sets = []
    for i in range(1, 4):
        w = row.get(f"W{i}")
        l = row.get(f"L{i}")
        if pd.isna(w) or pd.isna(l):
            break
        w_int = int(w)
        l_int = int(l)
        sets.append(f"{w_int}-{l_int}")

    score = " ".join(sets)

    if str(row.get("Comment", "")).strip().lower() == "retired":
        score += " RET"

    return score if score else ""


def _get_draw_size(tourney_name: str, level: str) -> int:
    """Determine draw size based on tournament name and level."""
    if tourney_name in DRAW_128_TOURNEYS:
        return 128
    if tourney_name in DRAW_64_TOURNEYS:
        return 64
    if level == "F":
        return 8
    return TIER_DRAW_SIZE.get(level, 32)


def _get_round(td_round: str, draw_size: int) -> str:
    """Map tennis-data.co.uk round name to Sackmann abbreviation."""
    if draw_size >= 128:
        return ROUND_MAP_128.get(td_round, td_round)
    elif draw_size >= 64:
        return ROUND_MAP_64.get(td_round, td_round)
    else:
        return ROUND_MAP.get(td_round, td_round)


def _lookup_player(td_name: str, player_lookup: dict):
    """Look up a tennis-data.co.uk player name in the lookup table.

    Tries multiple strategies to match compound names:
    0. Manual overrides for known mismatches
    1. Direct lookup: 'Swiatek I.' or 'Fernandez L.A.'
    2. Compound last name: 'Bolsova Zadoinov A.' -> try 'Bolsova Zadoinov A.',
       then 'Zadoinov A.' etc.
    3. Compound last name with initial as part: 'Wong Hong Yi C.' could be
       last='Wong Hong Yi' initial='C.'

    Returns (full_name, player_id, hand, ht, ioc) or None.
    """
    td_name = td_name.strip()

    # Check manual overrides first
    override = MANUAL_NAME_OVERRIDES.get(td_name)
    if override:
        return override

    # Direct lookup
    info = player_lookup.get(td_name)
    if info:
        return info

    # Split into parts and try different last/initial splits
    # E.g., 'Bolsova Zadoinov A.' -> parts = ['Bolsova', 'Zadoinov', 'A.']
    # Try: last='Bolsova Zadoinov', init='A.' (already tried above)
    #      last='Bolsova', init='Zadoinov'  -- unlikely but try
    # E.g., 'Van den Broek I.L.' -> try 'Van den Broek I.L.'
    parts = td_name.split()
    if len(parts) >= 3:
        # The initial is usually the last part
        initial_part = parts[-1]
        # Try progressively shorter last names
        for split_idx in range(len(parts) - 2, 0, -1):
            last = " ".join(parts[:split_idx])
            init = " ".join(parts[split_idx:])
            # But typically the format is 'Last Init.' so init is a single token
            key = f"{last} {init}"
            info = player_lookup.get(key)
            if info:
                return info

    return None


def convert(year: int, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Convert tennis-data.co.uk data for a given year to Sackmann format."""
    print(f"Loading source data for {year}...")
    src = pd.read_csv(SOURCE_FILE)
    src["Date"] = pd.to_datetime(src["Date"], format="mixed", dayfirst=True)
    src = src[src["Date"].dt.year == year].copy()

    if len(src) == 0:
        print(f"  No data found for {year}.")
        return pd.DataFrame(columns=SACKMANN_COLS)

    print(f"  Found {len(src)} matches across {src['Tournament'].nunique()} tournaments.")

    # Build player lookup
    print("  Building player lookup table...")
    player_lookup = _build_player_lookup(data_dir)
    print(f"  Player lookup has {len(player_lookup)} entries.")

    rows = []

    # Group by tournament + start date to assign tourney_id and match_num
    src = src.sort_values("Date")
    tournaments = src.groupby("Tournament")

    for tourney_td_name, tourney_df in tournaments:
        tourney_df = tourney_df.sort_values("Date")

        # Map tournament name
        sack_name = TOURNEY_NAME_MAP.get(tourney_td_name, tourney_td_name)

        # Get tourney_num
        tourney_num = TOURNEY_NUM_MAP.get(sack_name, None)
        if tourney_num is None:
            # Generate a synthetic number
            tourney_num = str(abs(hash(sack_name)) % 9000 + 1000)

        tourney_id = f"{year}-{tourney_num}"

        # Get level
        tier = tourney_df["Tier"].iloc[0]
        level = TIER_LEVEL_MAP.get(tier, "I")

        # Special overrides for specific tournaments
        if sack_name in ("Indian Wells", "Miami", "Madrid", "Rome",
                         "Beijing", "Toronto", "Cincinnati", "Wuhan",
                         "Doha", "Dubai"):
            level = "PM"
        if sack_name in ("Riyadh Finals",):
            level = "F"

        # Surface
        surface = tourney_df["Surface"].iloc[0]

        # Draw size
        draw_size = _get_draw_size(sack_name, level)

        # Tourney date (Monday of the first week, as YYYYMMDD integer)
        first_date = tourney_df["Date"].min()
        tourney_date_int = int(first_date.strftime("%Y%m%d"))

        # Assign match numbers (Sackmann uses ~100-300 range)
        # We start at 100 and increment
        match_num_start = 100
        for idx, (_, match) in enumerate(tourney_df.iterrows()):
            match_num = match_num_start + idx

            # Look up winner
            w_td_name = str(match["Winner"]).strip()
            w_info = _lookup_player(w_td_name, player_lookup)
            if w_info:
                winner_name, winner_id, winner_hand, winner_ht, winner_ioc = w_info
            else:
                # Try to construct a reasonable name: "Last F." -> "F. Last"
                parts = w_td_name.rsplit(" ", 1)
                if len(parts) == 2 and parts[1].endswith("."):
                    winner_name = f"{parts[1]} {parts[0]}"
                else:
                    winner_name = w_td_name
                winner_id = ""
                winner_hand = ""
                winner_ht = ""
                winner_ioc = ""

            # Look up loser
            l_td_name = str(match["Loser"]).strip()
            l_info = _lookup_player(l_td_name, player_lookup)
            if l_info:
                loser_name, loser_id, loser_hand, loser_ht, loser_ioc = l_info
            else:
                parts = l_td_name.rsplit(" ", 1)
                if len(parts) == 2 and parts[1].endswith("."):
                    loser_name = f"{parts[1]} {parts[0]}"
                else:
                    loser_name = l_td_name
                loser_id = ""
                loser_hand = ""
                loser_ht = ""
                loser_ioc = ""

            # Score
            score = _build_score(match)

            # Round
            td_round = str(match["Round"]).strip()
            rnd = _get_round(td_round, draw_size)

            # Ranks and points
            w_rank = match.get("WRank")
            w_pts = match.get("WPts")
            l_rank = match.get("LRank")
            l_pts = match.get("LPts")

            row = {
                "tourney_id": tourney_id,
                "tourney_name": sack_name,
                "surface": surface,
                "draw_size": draw_size,
                "tourney_level": level,
                "tourney_date": tourney_date_int,
                "match_num": match_num,
                "winner_id": winner_id if winner_id else "",
                "winner_seed": "",
                "winner_entry": "",
                "winner_name": winner_name,
                "winner_hand": winner_hand if winner_hand else "",
                "winner_ht": winner_ht if winner_ht and not pd.isna(winner_ht) else "",
                "winner_ioc": winner_ioc if winner_ioc else "",
                "winner_age": "",
                "loser_id": loser_id if loser_id else "",
                "loser_seed": "",
                "loser_entry": "",
                "loser_name": loser_name,
                "loser_hand": loser_hand if loser_hand else "",
                "loser_ht": loser_ht if loser_ht and not pd.isna(loser_ht) else "",
                "loser_ioc": loser_ioc if loser_ioc else "",
                "loser_age": "",
                "score": score,
                "best_of": 3,
                "round": rnd,
                "minutes": "",
                "w_ace": "", "w_df": "", "w_svpt": "", "w_1stIn": "",
                "w_1stWon": "", "w_2ndWon": "", "w_SvGms": "",
                "w_bpSaved": "", "w_bpFaced": "",
                "l_ace": "", "l_df": "", "l_svpt": "", "l_1stIn": "",
                "l_1stWon": "", "l_2ndWon": "", "l_SvGms": "",
                "l_bpSaved": "", "l_bpFaced": "",
                "winner_rank": int(w_rank) if pd.notna(w_rank) else "",
                "winner_rank_points": int(w_pts) if pd.notna(w_pts) else "",
                "loser_rank": int(l_rank) if pd.notna(l_rank) else "",
                "loser_rank_points": int(l_pts) if pd.notna(l_pts) else "",
            }
            rows.append(row)

    result = pd.DataFrame(rows, columns=SACKMANN_COLS)

    # Sort by tourney_date, then match_num
    result = result.sort_values(["tourney_date", "tourney_id", "match_num"]).reset_index(drop=True)

    return result


def main():
    parser = argparse.ArgumentParser(description="Convert tennis-data.co.uk to Sackmann format")
    parser.add_argument("--years", nargs="+", type=int, default=[2025],
                        help="Years to convert (default: 2025)")
    args = parser.parse_args()

    for year in args.years:
        df = convert(year)
        if len(df) == 0:
            print(f"  Skipping {year} — no data.")
            continue

        out_path = DATA_DIR / f"wta_matches_{year}.csv"
        df.to_csv(out_path, index=False)
        print(f"  Wrote {len(df)} matches to {out_path}")

        # Summary stats
        dates = df["tourney_date"].astype(str)
        first = dates.min()
        last = dates.max()
        first_fmt = f"{first[:4]}-{first[4:6]}-{first[6:]}"
        last_fmt = f"{last[:4]}-{last[4:6]}-{last[6:]}"
        print(f"  Date range: {first_fmt} to {last_fmt}")
        print(f"  Tournaments: {df['tourney_name'].nunique()}")

        # Check player name match rate
        named = df[df["winner_id"] != ""]
        pct = len(named) / len(df) * 100 if len(df) > 0 else 0
        print(f"  Player ID match rate: {pct:.1f}% ({len(named)}/{len(df)} matches)")


if __name__ == "__main__":
    main()
