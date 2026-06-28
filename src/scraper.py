"""Respectful scraper for tennisabstract.com WTA player statistics.

robots.txt policy (as of 2025):
    Disallow: /jsfrags/
    Disallow: /jsmatches/
    Disallow: /jsplayers/
    Allow:    /cgi-bin/wplayer.cgi   (player profile pages)

This module only fetches from the allowed /cgi-bin/wplayer.cgi path.
The detailed match/stats tables on the site are served from /jsfrags/ (blocked),
so we extract the biographical and summary data embedded as JavaScript variables
directly in the CGI response.

Rate limiting: minimum 2 seconds between requests.
Caching: results saved to data/player_stats_cache.json.
"""

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_URL = "https://www.tennisabstract.com/cgi-bin/wplayer.cgi"
CACHE_PATH = Path(__file__).parent.parent / "data" / "player_stats_cache.json"
REQUEST_DELAY = 2.0  # seconds between requests (respectful crawling)

USER_AGENT = (
    "Mozilla/5.0 (compatible; tennis-research-bot/1.0; "
    "academic WTA prediction project; respectful scraper)"
)

# JS variable names to extract from the CGI response.
# These are scalar variables defined as:  var name = value;
# Values can be integers, floats, quoted strings, or quoted numeric strings.
_JS_INT_VARS = [
    "currentrank",
    "peakrank",
    "peakfirst",   # YYYYMMDD
    "peaklast",    # YYYYMMDD
    "dob",         # YYYYMMDD
    "ht",          # height in cm
    "active",      # 1 = active, 0 = retired
    "shortlist",
    "careerjs",
]

_JS_STR_VARS = [
    "nameparam",
    "fullname",
    "lastname",
    "hand",         # 'R', 'L', 'U'
    "backhand",     # '1' or '2' (one-handed / two-handed)
    "country",      # IOC 3-letter code
    "twitter",
    "itf_id",
    "wiki_id",
    "elo_rating",
    "elo_rank",
    "current_dubs",
    "peak_dubs",
    "lastdate",     # YYYYMMDD (last match, retired players)
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_last_request_time: float = 0.0


def _respectful_sleep() -> None:
    """Enforce at least REQUEST_DELAY seconds between HTTP requests."""
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < REQUEST_DELAY:
        time.sleep(REQUEST_DELAY - elapsed)
    _last_request_time = time.monotonic()


def _fetch_url(url: str, timeout: int = 30) -> Optional[str]:
    """Fetch a URL and return the decoded response body, or None on error.

    Applies rate-limiting before each request.
    """
    _respectful_sleep()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            charset = "utf-8"
            ct = resp.headers.get_content_charset()
            if ct:
                charset = ct
            return resp.read().decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        print(f"[scraper] HTTP {exc.code} fetching {url}")
        return None
    except urllib.error.URLError as exc:
        print(f"[scraper] URL error fetching {url}: {exc.reason}")
        return None
    except Exception as exc:  # noqa: BLE001
        print(f"[scraper] Unexpected error fetching {url}: {exc}")
        return None


def _extract_js_vars(html: str) -> dict:
    """Extract scalar JavaScript variable declarations from raw HTML.

    Handles patterns like:
        var currentrank = 2;           -- unquoted integer (active players)
        var currentrank = '""';        -- quoted placeholder (retired players)
        var fullname = 'Iga Swiatek';
        var elo_rating = '2109';
        var current_dubs = '"UNR"';
        var lastdate = 20220829;
    """
    stats: dict = {}

    # All variable names we want to extract (union of int + str lists)
    all_vars = _JS_INT_VARS + _JS_STR_VARS

    for var in all_vars:
        # Try unquoted numeric value first:  var name = 123;
        m = re.search(
            rf"var\s+{re.escape(var)}\s*=\s*(-?\d+(?:\.\d+)?)\s*;",
            html,
        )
        if m:
            val_str = m.group(1)
            try:
                stats[var] = int(val_str) if "." not in val_str else float(val_str)
            except ValueError:
                stats[var] = val_str
            continue

        # Try single-quoted string value:  var name = 'value';
        m = re.search(
            rf"var\s+{re.escape(var)}\s*=\s*'([^']*)'\s*;",
            html,
        )
        if m:
            val = m.group(1).strip('"')  # strip inner double-quotes like '"UNR"'
            # Coerce numeric strings to numbers
            if re.fullmatch(r"-?\d+", val):
                stats[var] = int(val)
            elif re.fullmatch(r"-?\d+\.\d+", val):
                stats[var] = float(val)
            else:
                # Empty or placeholder ("") -> None
                stats[var] = val if val else None

    return stats


def _parse_date(yyyymmdd) -> Optional[str]:
    """Convert an integer YYYYMMDD to an ISO date string, or None if invalid."""
    if yyyymmdd is None:
        return None
    s = str(int(yyyymmdd))
    if len(s) != 8:
        return None
    try:
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    except Exception:  # noqa: BLE001
        return None


def _normalise_stats(raw: dict, player_name: str) -> dict:
    """Normalise raw JS var dict into a clean stats dict."""
    stats: dict = {"player_name": player_name}

    # Copy all raw vars first so nothing is lost
    stats.update(raw)

    # Add human-readable date fields alongside the raw YYYYMMDD ints
    for date_key in ("dob", "peakfirst", "peaklast", "lastdate"):
        if date_key in raw:
            stats[f"{date_key}_iso"] = _parse_date(raw[date_key])

    # Derived boolean
    if "active" in raw:
        stats["is_active"] = bool(raw["active"])

    # Elo as numbers
    for k in ("elo_rating", "elo_rank"):
        if k in raw:
            try:
                stats[k] = int(raw[k])
            except (ValueError, TypeError):
                pass  # keep as-is

    # Doubles rank — strip surrounding quotes if present
    for k in ("current_dubs", "peak_dubs"):
        if k in raw:
            val = str(raw[k]).strip('"')
            if val.upper() == "UNR":
                stats[k] = None
            elif re.fullmatch(r"\d+", val):
                stats[k] = int(val)
            else:
                stats[k] = val

    return stats


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _load_cache() -> dict:
    """Load the JSON cache from disk, returning empty dict if absent."""
    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_cache(cache: dict) -> None:
    """Persist the cache dict to disk as JSON."""
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_player_stats(player_name: str, use_cache: bool = True) -> dict:
    """Fetch and return stats for a single player from tennisabstract.com.

    Fetches https://www.tennisabstract.com/cgi-bin/wplayer.cgi?p={player_name}
    and extracts all scalar JavaScript variables embedded in the page (player
    profile data: ranking, Elo, DOB, height, hand, country, peak ranking, etc.).

    Note: The detailed stats tables (serve speed, career splits, surface splits,
    return stats) are loaded from /jsfrags/ which is disallowed by robots.txt
    and therefore NOT fetched by this scraper.

    Args:
        player_name: CamelCase player name used by tennisabstract.com,
                     e.g. "IgaSwiatek", "AshleighBarty", "SerenaWilliams".
        use_cache:   If True, return cached result if available and skip fetch.

    Returns:
        dict with extracted stats, or empty dict with 'error' key on failure.
    """
    cache = _load_cache() if use_cache else {}

    if use_cache and player_name in cache:
        return cache[player_name]

    url = f"{BASE_URL}?p={player_name}"
    print(f"[scraper] Fetching {url}")

    html = _fetch_url(url)
    if html is None:
        return {"player_name": player_name, "error": "fetch_failed"}

    # Detect "player not found" responses (page is very short or lacks nameparam)
    if f"'{player_name}'" not in html and f'"{player_name}"' not in html:
        # Double-check: page should define var nameparam = 'PlayerName';
        if "var nameparam" not in html:
            return {"player_name": player_name, "error": "player_not_found"}

    raw = _extract_js_vars(html)
    if not raw:
        return {"player_name": player_name, "error": "parse_failed"}

    stats = _normalise_stats(raw, player_name)

    # Update cache
    cache[player_name] = stats
    _save_cache(cache)

    return stats


def get_player_match_history(player_name: str) -> pd.DataFrame:
    """Return available match history for a player from tennisabstract.com.

    The detailed match-by-match data on tennisabstract.com is served from
    /jsfrags/ and /jsmatches/ paths, both of which are disallowed by robots.txt.
    This function therefore returns an empty DataFrame with a note column, and
    falls back to returning whatever profile-level data IS available.

    Args:
        player_name: CamelCase player name, e.g. "IgaSwiatek".

    Returns:
        Empty DataFrame (match history is in robots.txt-blocked /jsfrags/).
    """
    print(
        f"[scraper] Note: match history for {player_name} lives in "
        "/jsfrags/ (disallowed by robots.txt) — returning empty DataFrame."
    )
    # Return an empty frame with the expected schema so downstream code
    # can handle it without crashing.
    return pd.DataFrame(
        columns=[
            "player_name",
            "date",
            "opponent",
            "tournament",
            "surface",
            "round",
            "result",
            "score",
        ]
    )


def scrape_top_players(
    matches_df: pd.DataFrame,
    n: int = 100,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Scrape tennisabstract.com profile stats for the top N most-active players.

    Identifies the N players with the most matches in matches_df, maps their
    player IDs to tennisabstract.com names (FirstnameLastname, no spaces),
    fetches each player's profile page, and returns a DataFrame of stats.

    Results are cached to data/player_stats_cache.json.

    Args:
        matches_df:  DataFrame with columns winner_id, loser_id, winner_name,
                     loser_name (standard Jeff Sackmann WTA CSV format).
        n:           Number of top players to scrape.
        use_cache:   Whether to use cached results.

    Returns:
        DataFrame where each row is a player with their scraped stats.
    """
    # ------------------------------------------------------------------
    # Step 1: Find the top N most frequent players by match count
    # ------------------------------------------------------------------
    winner_counts = matches_df["winner_id"].value_counts()
    loser_counts = matches_df["loser_id"].value_counts()
    total_counts = winner_counts.add(loser_counts, fill_value=0)
    top_ids = total_counts.nlargest(n).index.tolist()

    # ------------------------------------------------------------------
    # Step 2: Build player_id -> tennisabstract name mapping
    # ------------------------------------------------------------------
    # Load wta_players.csv for authoritative names
    players_csv = Path(__file__).parent.parent / "data" / "wta_players.csv"
    if players_csv.exists():
        players_df = pd.read_csv(players_csv)
        # Build id -> (first_name, last_name) lookup
        id_to_name: dict = {}
        for _, row in players_df.iterrows():
            pid = row.get("player_id")
            first = str(row.get("name_first", "")).strip()
            last = str(row.get("name_last", "")).strip()
            if pid and first and last:
                # tennisabstract uses CamelCase: FirstLast, no spaces, no accents kept
                ta_name = _to_ta_name(first, last)
                id_to_name[int(pid)] = ta_name
    else:
        # Fall back: extract names from match data columns
        id_to_name = _build_name_map_from_matches(matches_df)

    # ------------------------------------------------------------------
    # Step 3: Scrape each player's stats page
    # ------------------------------------------------------------------
    all_stats = []
    scraped = 0
    skipped = 0

    for pid in top_ids:
        ta_name = id_to_name.get(int(pid))
        if not ta_name:
            print(f"[scraper] No name mapping for player_id={pid}, skipping.")
            skipped += 1
            continue

        stats = get_player_stats(ta_name, use_cache=use_cache)
        stats["player_id"] = int(pid)
        stats["match_count"] = int(total_counts[pid])
        all_stats.append(stats)
        scraped += 1

        # Progress reporting
        if scraped % 10 == 0:
            print(f"[scraper] Scraped {scraped}/{n} players ({skipped} skipped)...")

    print(f"[scraper] Done. Scraped {scraped} players, skipped {skipped}.")

    if not all_stats:
        return pd.DataFrame()

    result_df = pd.DataFrame(all_stats)
    # Move player_id to front
    cols = ["player_id", "player_name", "match_count"] + [
        c for c in result_df.columns if c not in ("player_id", "player_name", "match_count")
    ]
    result_df = result_df[[c for c in cols if c in result_df.columns]]
    return result_df


# ---------------------------------------------------------------------------
# Name normalisation helpers
# ---------------------------------------------------------------------------

# Diacritic -> ASCII transliteration table for player name normalisation.
# tennisabstract.com uses ASCII-only CamelCase names (e.g. IgaSwiatek).
# Using a dict-based approach avoids str.maketrans length-mismatch errors.
_DIACRITIC_MAP = str.maketrans(
    {
        # A
        "À": "A", "Á": "A", "Â": "A", "Ã": "A", "Ä": "A", "Å": "A",
        "à": "a", "á": "a", "â": "a", "ã": "a", "ä": "a", "å": "a",
        "Ā": "A", "ā": "a", "Ă": "A", "ă": "a", "Ą": "A", "ą": "a",
        # AE
        "Æ": "Ae", "æ": "ae",
        # C
        "Ç": "C", "ç": "c", "Ć": "C", "ć": "c", "Č": "C", "č": "c",
        # D
        "Ð": "D", "ð": "d", "Đ": "D", "đ": "d",
        # E
        "È": "E", "É": "E", "Ê": "E", "Ë": "E",
        "è": "e", "é": "e", "ê": "e", "ë": "e",
        "Ē": "E", "ē": "e", "Ę": "E", "ę": "e",
        # G
        "Ğ": "G", "ğ": "g",
        # I
        "Ì": "I", "Í": "I", "Î": "I", "Ï": "I",
        "ì": "i", "í": "i", "î": "i", "ï": "i",
        "Ī": "I", "ī": "i",
        # L
        "Ł": "L", "ł": "l",
        # N
        "Ñ": "N", "ñ": "n", "Ń": "N", "ń": "n",
        # O
        "Ò": "O", "Ó": "O", "Ô": "O", "Õ": "O", "Ö": "O", "Ø": "O",
        "ò": "o", "ó": "o", "ô": "o", "õ": "o", "ö": "o", "ø": "o",
        "Ō": "O", "ō": "o", "Ő": "O", "ő": "o",
        # OE
        "Œ": "Oe", "œ": "oe",
        # S
        "Š": "S", "š": "s", "Ś": "S", "ś": "s",
        # SS
        "ß": "ss",
        # T
        "Þ": "Th", "þ": "th",
        # U
        "Ù": "U", "Ú": "U", "Û": "U", "Ü": "U",
        "ù": "u", "ú": "u", "û": "u", "ü": "u",
        "Ū": "U", "ū": "u", "Ű": "U", "ű": "u",
        # Y
        "Ý": "Y", "ý": "y", "ÿ": "y", "Ÿ": "Y",
        # Z
        "Ž": "Z", "ž": "z", "Ź": "Z", "ź": "z", "Ż": "Z", "ż": "z",
    }
)


def _to_ta_name(first: str, last: str) -> str:
    """Convert first and last name to tennisabstract.com CamelCase key.

    Examples:
        "Iga", "Swiatek"  -> "IgaSwiatek"
        "Ashleigh", "Barty" -> "AshleighBarty"
        "Daria", "Saville" -> "DariaSaville"
    """
    def clean(s: str) -> str:
        s = s.translate(_DIACRITIC_MAP)
        # Remove any remaining non-ASCII characters
        s = s.encode("ascii", errors="ignore").decode("ascii")
        # Remove spaces, hyphens, apostrophes; title-case each word
        parts = re.split(r"[\s\-']+", s)
        return "".join(p.capitalize() for p in parts if p)

    return clean(first) + clean(last)


def _build_name_map_from_matches(matches_df: pd.DataFrame) -> dict:
    """Fallback: build player_id -> ta_name from winner/loser name columns."""
    id_to_name: dict = {}
    for side in ("winner", "loser"):
        id_col = f"{side}_id"
        name_col = f"{side}_name"
        if id_col not in matches_df.columns or name_col not in matches_df.columns:
            continue
        sub = matches_df[[id_col, name_col]].dropna().drop_duplicates(subset=[id_col])
        for _, row in sub.iterrows():
            pid = int(row[id_col])
            if pid in id_to_name:
                continue
            raw_name = str(row[name_col]).strip()
            # Format in Sackmann CSVs: "Last F." or "Lastname, Firstname"
            # Try to split and reconstruct CamelCase
            ta_name = _name_str_to_ta(raw_name)
            if ta_name:
                id_to_name[pid] = ta_name
    return id_to_name


def _name_str_to_ta(name: str) -> Optional[str]:
    """Best-effort conversion of a match CSV name string to a TA key.

    Sackmann CSV player names are formatted as "Last F." in match rows
    but sometimes as full "Firstname Lastname".
    """
    name = name.strip()
    if not name:
        return None

    # Pattern: "Lastname, Firstname"
    if "," in name:
        parts = name.split(",", 1)
        last = parts[0].strip()
        first = parts[1].strip()
        return _to_ta_name(first, last)

    # Pattern: "Firstname Lastname" (space-separated, 2+ words)
    parts = name.split()
    if len(parts) >= 2:
        first = parts[0]
        last = " ".join(parts[1:])
        return _to_ta_name(first, last)

    # Single token — can't reliably split, return as-is capitalised
    return name.capitalize()
