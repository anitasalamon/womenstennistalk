"""Scrape 2025 WTA match data from tennisabstract.com using Firecrawl.

Uses the Firecrawl SDK to render each player's page and extract the markdown
table of matches, then parses rows for 2025 only.

Caches raw markdown per player to data/ta_cache/ to avoid re-scraping.
Deduplicates matches (same match appears on both players' pages).
Saves final CSV to data/ta_2025_matches.csv.
"""

import sys
import os
import re
import time
import unicodedata
from pathlib import Path
from collections import Counter

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
CACHE_DIR = DATA_DIR / "ta_cache"
OUTPUT_CSV = DATA_DIR / "ta_2025_matches.csv"
FIRECRAWL_API_KEY = os.environ.get("FIRECRAWL_API_KEY", "")
REQUEST_DELAY = 2.0  # seconds between Firecrawl calls
BASE_URL = "https://www.tennisabstract.com/cgi-bin/wplayer.cgi"

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

sys.path.insert(0, str(PROJECT_DIR))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Diacritic normalisation (reused from src/scraper.py)
# ---------------------------------------------------------------------------

_DIACRITIC_MAP = str.maketrans(
    {
        "À": "A", "Á": "A", "Â": "A", "Ã": "A", "Ä": "A", "Å": "A",
        "à": "a", "á": "a", "â": "a", "ã": "a", "ä": "a", "å": "a",
        "Ā": "A", "ā": "a", "Ă": "A", "ă": "a", "Ą": "A", "ą": "a",
        "Æ": "Ae", "æ": "ae",
        "Ç": "C", "ç": "c", "Ć": "C", "ć": "c", "Č": "C", "č": "c",
        "Ð": "D", "ð": "d", "Đ": "D", "đ": "d",
        "È": "E", "É": "E", "Ê": "E", "Ë": "E",
        "è": "e", "é": "e", "ê": "e", "ë": "e",
        "Ē": "E", "ē": "e", "Ę": "E", "ę": "e",
        "Ğ": "G", "ğ": "g",
        "Ì": "I", "Í": "I", "Î": "I", "Ï": "I",
        "ì": "i", "í": "i", "î": "i", "ï": "i",
        "Ī": "I", "ī": "i",
        "Ł": "L", "ł": "l",
        "Ñ": "N", "ñ": "n", "Ń": "N", "ń": "n",
        "Ò": "O", "Ó": "O", "Ô": "O", "Õ": "O", "Ö": "O", "Ø": "O",
        "ò": "o", "ó": "o", "ô": "o", "õ": "o", "ö": "o", "ø": "o",
        "Ō": "O", "ō": "o", "Ő": "O", "ő": "o",
        "Œ": "Oe", "œ": "oe",
        "Š": "S", "š": "s", "Ś": "S", "ś": "s",
        "ß": "ss",
        "Þ": "Th", "þ": "th",
        "Ù": "U", "Ú": "U", "Û": "U", "Ü": "U",
        "ù": "u", "ú": "u", "û": "u", "ü": "u",
        "Ū": "U", "ū": "u", "Ű": "U", "ű": "u",
        "Ý": "Y", "ý": "y", "ÿ": "y", "Ÿ": "Y",
        "Ž": "Z", "ž": "z", "Ź": "Z", "ź": "z", "Ż": "Z", "ż": "z",
    }
)


def _to_ta_name(first: str, last: str) -> str:
    """Convert first/last name to tennisabstract CamelCase key (e.g. IgaSwiatek)."""
    def clean(s: str) -> str:
        s = s.translate(_DIACRITIC_MAP)
        s = s.encode("ascii", errors="ignore").decode("ascii")
        parts = re.split(r"[\s\-']+", s)
        return "".join(p.capitalize() for p in parts if p)
    return clean(first) + clean(last)


# ---------------------------------------------------------------------------
# Step 1: Identify top 30 most active players
# ---------------------------------------------------------------------------

def get_top_player_ids(n: int = 30) -> list:
    """Return the top N player IDs by match count (2023–2024 data)."""
    from src.data_loader import load_matches
    print("Loading 2023–2024 match data to identify top players...")
    m = load_matches(2023, 2024)
    c = Counter()
    for _, row in m.iterrows():
        c[row["winner_id"]] += 1
        c[row["loser_id"]] += 1
    top_ids = [pid for pid, _ in c.most_common(n)]
    print(f"  Found {len(top_ids)} top players.")
    return top_ids


# ---------------------------------------------------------------------------
# Step 2: Map player IDs to tennisabstract names
# ---------------------------------------------------------------------------

def build_id_to_ta_name(top_ids: list) -> dict:
    """Map player IDs to tennisabstract CamelCase names via wta_players.csv."""
    players_csv = DATA_DIR / "wta_players.csv"
    players_df = pd.read_csv(players_csv)

    id_to_ta: dict = {}
    for _, row in players_df.iterrows():
        pid = row.get("player_id")
        first = str(row.get("name_first", "")).strip()
        last = str(row.get("name_last", "")).strip()
        if pid and first and last and first != "nan" and last != "nan":
            id_to_ta[int(pid)] = _to_ta_name(first, last)

    result = {}
    for pid in top_ids:
        ta_name = id_to_ta.get(int(pid))
        if ta_name:
            result[int(pid)] = ta_name
        else:
            print(f"  Warning: no name found for player_id={pid}")

    return result


# ---------------------------------------------------------------------------
# Step 3: Scrape / cache raw markdown per player
# ---------------------------------------------------------------------------

def fetch_player_markdown(ta_name: str) -> str | None:
    """Fetch player page markdown via Firecrawl, using disk cache."""
    cache_path = CACHE_DIR / f"{ta_name}.md"

    # Return cached version if available
    if cache_path.exists():
        print(f"  [cache] Using cached markdown for {ta_name}")
        return cache_path.read_text(encoding="utf-8")

    # Scrape via Firecrawl
    from firecrawl import FirecrawlApp
    app = FirecrawlApp(api_key=FIRECRAWL_API_KEY)
    url = f"{BASE_URL}?p={ta_name}&f=ACareerqq"
    print(f"  [firecrawl] Scraping {url}")

    try:
        result = app.scrape(url, formats=["markdown"])
        md = result.markdown
        if not md:
            print(f"  Warning: empty markdown for {ta_name}")
            return None
        # Cache to disk
        cache_path.write_text(md, encoding="utf-8")
        return md
    except Exception as exc:
        print(f"  Error scraping {ta_name}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Step 4: Parse markdown table rows for 2025 matches
# ---------------------------------------------------------------------------

# Month abbreviation -> zero-padded number
_MONTH_MAP = {
    "Jan": "01", "Feb": "02", "Mar": "03", "Apr": "04",
    "May": "05", "Jun": "06", "Jul": "07", "Aug": "08",
    "Sep": "09", "Oct": "10", "Nov": "11", "Dec": "12",
}

# Normalise non-breaking hyphens and similar date separators
def _normalise_date_str(s: str) -> str:
    """Replace non-ASCII hyphens/dashes with regular hyphens."""
    # U+2011 non-breaking hyphen, U+2010 hyphen, U+2013 en-dash etc.
    return re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2015\uFE58\uFE63\uFF0D]", "-", s)


def parse_date(date_str: str) -> str | None:
    """Convert '13-Jan-2025' -> '2025-01-13', or None if unparseable."""
    date_str = _normalise_date_str(date_str).strip()
    m = re.match(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", date_str)
    if not m:
        return None
    day, mon, year = m.group(1), m.group(2), m.group(3)
    month_num = _MONTH_MAP.get(mon.capitalize())
    if not month_num:
        return None
    return f"{year}-{month_num}-{day.zfill(2)}"


def _strip_seed(name_part: str) -> str:
    """Remove leading seed notation like (1), (WC), (Q) etc. from a name."""
    return re.sub(r"^\([^)]*\)", "", name_part).strip()


def parse_match_result(result_str: str, player_ta_name: str) -> tuple[str, str, str]:
    """Parse the 'MatchResult' column from Tennis Abstract.

    Handles formats like:
      (5)Pegulad.(12)[Belinda Bencic](url) \\[SUI\\]
      (3)[Elena Rybakina](url) \\[KAZ\\]d.(5)Pegula
      (5)Pegulavs[Francesca Jones](url) \\[GBR\\]

    Returns (player_name_clean, opponent_name_clean, result_W_or_L).
    """
    result_str = result_str.strip()

    # Pre-clean: strip markdown links [text](url) -> text
    result_str = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", result_str)
    # Strip country tags \[USA\] or [USA]
    result_str = re.sub(r"\s*\\?\[([A-Z]{2,3})\\?\]\s*", "", result_str)

    # Skip "vs" matches (upcoming, no result yet)
    if "vs" in result_str and "d." not in result_str:
        return ("", "", "")

    # Split on "d." - may or may not have spaces around it
    m = re.match(r"^(.+?)d\.(.+)$", result_str)
    if not m:
        return ("", "", "")

    winner_part = _strip_seed(m.group(1))
    loser_part = _strip_seed(m.group(2))

    # Build a lowercase ASCII key from the ta_name for comparison
    ta_key = player_ta_name.lower()

    # Determine if this player was the winner or loser by checking if their
    # last name (from ta_name) appears in winner_part or loser_part
    # ta_name = "ArynaSabalenka" -> last part heuristic: split on capitals
    # We'll just compare last name tokens
    # Extract last name from ta_name: find first uppercase after index 0
    first_upper_after_0 = re.search(r"(?<=.)[A-Z]", player_ta_name)
    if first_upper_after_0:
        last_name = player_ta_name[first_upper_after_0.start():]
    else:
        last_name = player_ta_name

    last_name_lower = last_name.lower()

    winner_lower = winner_part.lower().replace(" ", "").replace("-", "").replace("'", "")
    loser_lower  = loser_part.lower().replace(" ", "").replace("-", "").replace("'", "")
    ta_lower     = last_name_lower.replace(" ", "")

    # Check winner
    if ta_lower in winner_lower:
        result = "W"
        player_name = winner_part
        opponent_name = loser_part
    elif ta_lower in loser_lower:
        result = "L"
        player_name = loser_part
        opponent_name = winner_part
    else:
        # Fallback: page player is typically in one of the two; guess by
        # checking if player_ta_name prefix (first name) matches
        first_name = player_ta_name[:first_upper_after_0.start()] if first_upper_after_0 else player_ta_name
        first_lower = first_name.lower()
        if first_lower and first_lower in winner_lower:
            result = "W"
            player_name = winner_part
            opponent_name = loser_part
        elif first_lower and first_lower in loser_lower:
            result = "L"
            player_name = loser_part
            opponent_name = winner_part
        else:
            # Can't determine; mark as unknown but keep data
            result = "?"
            player_name = winner_part
            opponent_name = loser_part

    return player_name, opponent_name, result


def _safe_float(s: str) -> float | None:
    """Parse a percentage string like '63.4%' or '63.4' or '25.0% (1/4)' to float."""
    if not s:
        return None
    # Strip trailing fraction like " (1/4)" from bp_saved format
    s = re.sub(r"\s*\(\d+/\d+\).*", "", s)
    s = s.strip().rstrip("%").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(s: str) -> int | None:
    """Parse an integer string, or None."""
    s = s.strip()
    try:
        return int(s)
    except ValueError:
        return None


def _parse_duration(s: str) -> int | None:
    """Parse duration like '1:55' (h:mm) or '55' (minutes) to total minutes."""
    if not s:
        return None
    s = s.strip()
    m = re.match(r'^(\d+):(\d+)$', s)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    try:
        return int(s)
    except ValueError:
        return None


def parse_markdown_table(md: str, player_ta_name: str) -> list[dict]:
    """Parse all 2025 match rows from the player's markdown table.

    Expected columns (approx):
      Date | Tournament | Surface | Round | Seed | OppRank | MatchResult |
      Score | SvRating | Ace% | DF% | 1stSv% | 1stSvWon% | 2ndSvWon% |
      BPSaved% | Duration

    Returns list of row dicts.
    """
    rows = []

    for line in md.splitlines():
        line = line.strip()

        # Must be a pipe-delimited table row
        if not line.startswith("|"):
            continue

        # Skip header / separator rows
        if re.match(r"^\|[-| :]+\|$", line):
            continue

        cells = [c.strip() for c in line.split("|")]
        # Remove empty first/last cells from leading/trailing |
        if cells and cells[0] == "":
            cells = cells[1:]
        if cells and cells[-1] == "":
            cells = cells[:-1]

        if len(cells) < 7:
            continue

        # Cell 0: Date
        raw_date = _normalise_date_str(cells[0])
        date_parsed = parse_date(raw_date)
        if not date_parsed:
            continue  # skip non-date rows (headers, footers)

        # Filter to 2025 only
        if not date_parsed.startswith("2025"):
            continue

        # Cell 1: Tournament name
        tournament = cells[1] if len(cells) > 1 else ""
        # Strip markdown links [text](url) -> text
        tournament = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", tournament).strip()

        # Cell 2: Surface
        surface = cells[2] if len(cells) > 2 else ""

        # Cell 3: Round
        round_ = cells[3] if len(cells) > 3 else ""

        # Cell 4: Player seed (may be empty)
        seed = cells[4] if len(cells) > 4 else ""

        # Cell 5: Opponent rank
        opp_rank_str = cells[5] if len(cells) > 5 else ""

        # Cell 6: Match result string "Winner d. Loser"
        match_result_raw = cells[6] if len(cells) > 6 else ""
        # Strip markdown links
        match_result_raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", match_result_raw).strip()

        player_name, opponent_name, result = parse_match_result(match_result_raw, player_ta_name)

        # Cell 7: Score - strip charting links like [(ch)](url "tooltip")
        score = cells[7] if len(cells) > 7 else ""
        # Remove everything from [(ch)] onward (URL may contain nested parens)
        score = re.sub(r"\s*\[?\(ch\)\]?\(.*", "", score).strip()
        # Also strip any remaining markdown links
        score = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", score).strip()

        # Remaining cells: SvRating, Ace%, DF%, 1stSv%, 1stSvWon%, 2ndSvWon%, BPSaved%, Duration
        # Indices:           8        9      10    11       12          13          14          15
        sv_rating   = cells[8]  if len(cells) > 8  else ""
        ace_pct     = cells[9]  if len(cells) > 9  else ""
        df_pct      = cells[10] if len(cells) > 10 else ""
        first_sv    = cells[11] if len(cells) > 11 else ""
        first_sv_w  = cells[12] if len(cells) > 12 else ""
        second_sv_w = cells[13] if len(cells) > 13 else ""
        bp_saved    = cells[14] if len(cells) > 14 else ""
        duration    = cells[15] if len(cells) > 15 else ""

        rows.append({
            "date": date_parsed,
            "tournament": tournament,
            "surface": surface,
            "round": round_,
            "player_name": player_name,
            "opponent_name": opponent_name,
            "result": result,
            "score": score,
            "ace_pct": _safe_float(ace_pct),
            "df_pct": _safe_float(df_pct),
            "first_serve_pct": _safe_float(first_sv),
            "first_serve_won_pct": _safe_float(first_sv_w),
            "second_serve_won_pct": _safe_float(second_sv_w),
            "bp_saved_pct": _safe_float(bp_saved),
            "duration_minutes": _parse_duration(duration),
            # Keep raw player_ta_name so we can deduplicate
            "_ta_name": player_ta_name,
        })

    return rows


# ---------------------------------------------------------------------------
# Step 5: Deduplicate
# ---------------------------------------------------------------------------

def deduplicate_matches(all_rows: list[dict]) -> list[dict]:
    """Remove duplicate match records (same match from both players' pages).

    A match is identified by (date, tournament, round, sorted player names).
    Keep the row that has more stat data filled in (fewer None values).
    """
    seen: dict = {}  # key -> best row index
    result_rows: list = []

    for row in all_rows:
        p1 = row.get("player_name", "").lower().strip()
        p2 = row.get("opponent_name", "").lower().strip()
        key = (
            row.get("date", ""),
            row.get("tournament", "").lower(),
            row.get("round", "").lower(),
            tuple(sorted([p1, p2])),
        )
        nones = sum(1 for v in row.values() if v is None)
        if key not in seen:
            seen[key] = (len(result_rows), nones)
            result_rows.append(row)
        else:
            idx, prev_nones = seen[key]
            if nones < prev_nones:
                # Replace with better row
                result_rows[idx] = row
                seen[key] = (idx, nones)

    return result_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("WTA 2025 Match Scraper (Firecrawl + tennisabstract.com)")
    print("=" * 60)

    # Step 1: Top 30 player IDs
    top_ids = get_top_player_ids(30)

    # Step 2: Map IDs to TA names
    id_to_ta = build_id_to_ta_name(top_ids)
    print(f"\nWill scrape {len(id_to_ta)} players:")
    for pid, ta in id_to_ta.items():
        cached = (CACHE_DIR / f"{ta}.md").exists()
        print(f"  {pid} -> {ta}  {'(cached)' if cached else ''}")

    # Step 3 + 4: Scrape and parse
    all_rows: list[dict] = []
    total = len(id_to_ta)

    for i, (pid, ta_name) in enumerate(id_to_ta.items(), 1):
        print(f"\n[{i}/{total}] {ta_name}")

        # Check if already cached (no Firecrawl credit needed)
        already_cached = (CACHE_DIR / f"{ta_name}.md").exists()

        md = fetch_player_markdown(ta_name)
        if not already_cached:
            # Only sleep if we actually made a network request
            print(f"  Waiting {REQUEST_DELAY}s before next request...")
            time.sleep(REQUEST_DELAY)

        if not md:
            print(f"  Skipping {ta_name} (no markdown)")
            continue

        rows = parse_markdown_table(md, ta_name)
        print(f"  Parsed {len(rows)} 2025 match rows")
        all_rows.extend(rows)

    print(f"\nTotal raw rows (before dedup): {len(all_rows)}")

    # Step 5: Deduplicate
    deduped = deduplicate_matches(all_rows)
    print(f"Total rows after deduplication: {len(deduped)}")

    if not deduped:
        print("No 2025 match data found. Check player names / page format.")
        return

    # Step 6: Build final DataFrame and save
    df = pd.DataFrame(deduped)
    # Drop internal column
    df = df.drop(columns=["_ta_name"], errors="ignore")
    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")

    # Summary stats
    print("\n--- Summary ---")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Unique players: {df['player_name'].nunique()}")
    print(f"Unique tournaments: {df['tournament'].nunique()}")
    print(f"W/L breakdown:\n{df['result'].value_counts().to_string()}")
    print(f"\nSample rows:")
    print(df[["date", "tournament", "surface", "round", "player_name", "opponent_name",
              "result", "score"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
