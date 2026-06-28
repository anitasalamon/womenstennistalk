#!/usr/bin/env python3
"""Scrape missing MCP match charting data from tennisabstract.com.

Uses Firecrawl batch_scrape to fetch individual match charting pages
and parse Overview stats (Winners FH/BH, UFE FH/BH, serve stats).
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv(Path.home() / ".env", override=True)

DATA_DIR = Path(__file__).parent.parent / "data"
MCP_DIR = DATA_DIR / "mcp"
CACHE_DIR = MCP_DIR / "match_cache"
CACHE_DIR.mkdir(exist_ok=True)

BASE_URL = "https://www.tennisabstract.com/charting/"


def get_app():
    from firecrawl import FirecrawlApp
    api_key = os.environ.get("FIRECRAWL_API_KEY")
    if not api_key:
        print("ERROR: FIRECRAWL_API_KEY not set", file=sys.stderr)
        sys.exit(1)
    return FirecrawlApp(api_key=api_key)


def get_missing_match_ids():
    """Find WTA match IDs on the website but not in our GitHub data."""
    # Load GitHub match IDs
    gh_matches = pd.read_csv(MCP_DIR / "charting-w-matches.csv")
    gh_ids = set(gh_matches["match_id"].unique())

    # Load website match IDs from the index we scraped
    index_path = MCP_DIR / "charting_index.md"
    if not index_path.exists():
        print("ERROR: Run the index scrape first", file=sys.stderr)
        sys.exit(1)

    md = index_path.read_text()
    web_ids = re.findall(r"(\d{8}-W-[^\s\)\"]+?)\.html", md)
    web_ids_set = set(web_ids)

    missing = web_ids_set - gh_ids

    # Filter out already cached
    cached = set()
    for f in CACHE_DIR.iterdir():
        if f.suffix == ".json":
            cached.add(f.stem)

    uncached = missing - cached
    return sorted(uncached, reverse=True)  # Most recent first


def parse_match_stats(md: str, match_id: str) -> dict | None:
    """Parse Overview stats from a charting match page.

    Format found in the page:
    ```
    STATS OVERVIEWA%DF%1stIn1st%2nd%BPSavedRPW%Winners (FH/BH)UFE (FH/BH)

    Player Name5.2%8.7%68.7%57.0%36.1%9/1646.1%39 (16/17)63 (31/22)
    Player Name0.0%2.3%73.4%58.5%41.2%19/2649.6%29 (16/13)45 (20/22)
    ```
    """
    lines = md.split("\n")
    stats_start = None

    for i, line in enumerate(lines):
        if "STATS OVERVIEW" in line:
            stats_start = i
            break

    if stats_start is None:
        return None

    # Extract player names from match_id
    # Format: 20260309-W-Tournament-Round-Player1-Player2
    parts = match_id.split("-")
    # Find player names (everything after round)
    # The match_id has format: DATE-W-TOURNEY-ROUND-PLAYER1-PLAYER2
    # But tourney and player names can have underscores and hyphens
    # Better to get names from the page content

    # Parse the two player stat lines after the header
    results = {"match_id": match_id, "players": []}

    for line in lines[stats_start + 1: stats_start + 20]:
        line = line.strip()
        if not line or "SET " in line:
            continue

        # Pattern: PlayerName + stats
        # Stats: A% DF% 1stIn 1st% 2nd% BP RPW% Winners(FH/BH) UFE(FH/BH)
        m = re.match(
            r"(.+?)"  # player name
            r"(\d+\.?\d*)%"  # ace %
            r"(\d+\.?\d*)%"  # df %
            r"(\d+\.?\d*)%"  # 1st in %
            r"(\d+\.?\d*)%"  # 1st won %
            r"(\d+\.?\d*)%"  # 2nd won %
            r"(\d+)/(\d{1,2})"  # bp saved/faced (max 2 digits for faced)
            r"(\d+\.?\d*)%"  # return pts won %
            r"(\d+)\s*\((\d+)/(\d+)\)"  # winners (fh/bh)
            r"(\d+)\s*\((\d+)/(\d+)\)",  # ufe (fh/bh)
            line,
        )
        if m:
            player_stats = {
                "player": m.group(1).strip(),
                "ace_pct": float(m.group(2)),
                "df_pct": float(m.group(3)),
                "first_in_pct": float(m.group(4)),
                "first_won_pct": float(m.group(5)),
                "second_won_pct": float(m.group(6)),
                "bp_saved": int(m.group(7)),
                "bp_faced": int(m.group(8)),
                "return_won_pct": float(m.group(9)),
                "winners": int(m.group(10)),
                "winners_fh": int(m.group(11)),
                "winners_bh": int(m.group(12)),
                "unforced": int(m.group(13)),
                "unforced_fh": int(m.group(14)),
                "unforced_bh": int(m.group(15)),
            }
            results["players"].append(player_stats)

            if len(results["players"]) == 2:
                break

    return results if len(results["players"]) == 2 else None


def scrape_batch(app, match_ids: list[str], batch_size: int = 50) -> list[dict]:
    """Scrape a batch of match pages using Firecrawl batch_scrape."""
    urls = [f"{BASE_URL}{mid}.html" for mid in match_ids]

    print(f"  Batch scraping {len(urls)} URLs...")
    try:
        results = app.batch_scrape(
            urls,
            formats=["markdown"],
            wait_for=8000,
            poll_interval=5,
            wait_timeout=300,
        )
    except Exception as e:
        print(f"  Batch scrape error: {e}", file=sys.stderr)
        return []

    parsed = []
    data_list = results.data if hasattr(results, 'data') else results
    for i, doc in enumerate(data_list):
        md = ""
        source_url = ""
        if hasattr(doc, 'markdown'):
            md = doc.markdown or ""
        elif isinstance(doc, dict):
            md = doc.get("markdown", "")

        # Extract the actual match_id from the page URL or content
        if hasattr(doc, 'metadata') and doc.metadata:
            meta = doc.metadata
            source_url = getattr(meta, 'source_url', '') or getattr(meta, 'sourceURL', '') or getattr(meta, 'url', '') or ''
        elif isinstance(doc, dict) and "metadata" in doc:
            source_url = doc["metadata"].get("sourceURL", "") or doc["metadata"].get("url", "")

        # Extract match_id from URL
        url_match = re.search(r"/charting/(\d{8}-W-[^\.]+)\.html", source_url)
        if url_match:
            mid = url_match.group(1)
        elif i < len(match_ids):
            # Fallback: try to identify from content
            mid = match_ids[i]
        else:
            continue

        stats = parse_match_stats(md, mid)
        if stats:
            parsed.append(stats)
            # Cache the parsed result
            cache_file = CACHE_DIR / f"{mid}.json"
            with open(cache_file, "w") as f:
                json.dump(stats, f)

    return parsed


def convert_to_overview_format(all_stats: list[dict]) -> pd.DataFrame:
    """Convert parsed stats to the same format as charting-w-stats-Overview.csv."""
    rows = []
    for match in all_stats:
        mid = match["match_id"]
        for p in match["players"]:
            # Estimate raw counts from percentages
            # We don't have exact serve_pts, so estimate from bp_faced
            rows.append({
                "match_id": mid,
                "player": p["player"],
                "set": "Total",
                "serve_pts": None,  # Not available from percentages alone
                "aces": None,
                "dfs": None,
                "first_in": None,
                "first_won": None,
                "second_in": None,
                "second_won": None,
                "bk_pts": p["bp_faced"],
                "bp_saved": p["bp_saved"],
                "return_pts": None,
                "return_pts_won": None,
                "winners": p["winners"],
                "winners_fh": p["winners_fh"],
                "winners_bh": p["winners_bh"],
                "unforced": p["unforced"],
                "unforced_fh": p["unforced_fh"],
                "unforced_bh": p["unforced_bh"],
                # Extra fields for player profiles
                "ace_pct": p["ace_pct"],
                "df_pct": p["df_pct"],
                "first_in_pct": p["first_in_pct"],
                "first_won_pct": p["first_won_pct"],
                "second_won_pct": p["second_won_pct"],
                "return_won_pct": p["return_won_pct"],
            })
    return pd.DataFrame(rows)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-credits", type=int, default=500,
                        help="Maximum API credits to use")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="URLs per batch request")
    args = parser.parse_args()

    missing = get_missing_match_ids()
    print(f"Missing matches (not in GitHub, not cached): {len(missing)}")

    if not missing:
        print("Nothing to scrape!")
        return

    # Limit by budget
    to_scrape = missing[:args.max_credits]
    print(f"Will scrape: {to_scrape[:3]}...")
    print(f"Credits to use: {len(to_scrape)}")

    app = get_app()
    all_stats = []

    # Load any existing cached results
    for f in CACHE_DIR.iterdir():
        if f.suffix == ".json":
            with open(f) as fh:
                stats = json.load(fh)
                if stats and "players" in stats and len(stats["players"]) == 2:
                    all_stats.append(stats)

    print(f"Already cached: {len(all_stats)} matches")

    # Process in batches
    for batch_start in range(0, len(to_scrape), args.batch_size):
        batch = to_scrape[batch_start:batch_start + args.batch_size]
        print(f"\nBatch {batch_start // args.batch_size + 1}: "
              f"{len(batch)} matches (total progress: {batch_start}/{len(to_scrape)})")

        parsed = scrape_batch(app, batch, args.batch_size)
        all_stats.extend(parsed)
        print(f"  Parsed: {len(parsed)} / {len(batch)} matches")

    print(f"\nTotal parsed matches: {len(all_stats)}")

    # Convert and save
    if all_stats:
        overview_df = convert_to_overview_format(all_stats)
        overview_df.to_csv(MCP_DIR / "charting-w-stats-Overview-scraped.csv", index=False)
        print(f"Saved {len(overview_df)} rows to charting-w-stats-Overview-scraped.csv")

        # Merge with existing Overview data
        existing = pd.read_csv(MCP_DIR / "charting-w-stats-Overview.csv")
        existing_ids = set(existing["match_id"].unique())
        new_rows = overview_df[~overview_df["match_id"].isin(existing_ids)]
        if len(new_rows) > 0:
            # Keep only columns that exist in the original
            orig_cols = list(existing.columns)
            new_rows_aligned = new_rows.reindex(columns=orig_cols)
            combined = pd.concat([existing, new_rows_aligned], ignore_index=True)
            combined.to_csv(MCP_DIR / "charting-w-stats-Overview.csv", index=False)
            print(f"Merged {len(new_rows)} new rows into Overview CSV "
                  f"(total: {len(combined)} rows, "
                  f"{combined['match_id'].nunique()} unique matches)")
        else:
            print("No new matches to merge")


if __name__ == "__main__":
    main()
