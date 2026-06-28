# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Rules

- Never use em dashes in code, comments, commit messages, or any generated text. Use hyphens (-), commas, or separate sentences instead.
- Never add opinions or subjective commentary in social media content. Pure data and stats only.

## Project Overview

WTA tennis match prediction system. A CatBoost model trained on 40+ years of Jeff Sackmann WTA data predicts match outcomes using ELO ratings, rolling serve stats, momentum, and advanced score-based features. Also includes a social media content engine ("WomensTennisTalk") for generating stat-driven posts and visual cards, and a Next.js dashboard backed by SQLite.

## Commands

```bash
# Activate virtualenv
source .venv/bin/activate

# Build/rebuild the SQLite database from CSVs (run after any CSV update)
python build_db.py              # Full rebuild (~4 min, creates tennis.db)
python build_db.py --since 2020 # Only recent years
python build_db.py --info       # Show DB stats

# Run the full prediction pipeline (load, features, train, evaluate)
python run_pipeline.py

# Predict specific matchups or simulate a tournament draw
python predict_miami.py
python predict_miami.py --matchup "Sabalenka" "Gauff"
python predict_miami.py --live --json out.json

# Cache the feature matrix to disk (avoids recomputing ELO etc.)
python src/cache_features.py

# Scrape 2025 match data from tennisabstract.com (requires FIRECRAWL_API_KEY)
python scrape_2025_matches.py

# Stats engine CLI (social content)
python social/stats_engine.py --no1
python social/stats_engine.py --h2h Sabalenka Rybakina
python social/stats_engine.py --bagels --tournament Miami
python social/stats_engine.py --report

# Generate post cards
python social/match_post.py --stat no1 --theme editorial
python social/match_post.py "Sabalenka" --event "Miami" --round SF

# Live data updates (requires FIRECRAWL_API_KEY)
python social/update.py --rankings
python social/update.py --tournament WTAMiami
python social/update.py --live-scores

# Web dashboard (Next.js, reads from tennis.db)
cd web && npm run dev

# Run experiment/test scripts
python test_enhanced.py
python test_modern_era.py
```

## Architecture

### Data Flow

Raw CSVs (Sackmann format in `data/`) -> `build_db.py` -> `tennis.db` (SQLite, single file) -> Next.js dashboard + Python tools.

For ML training: CSVs -> `data_loader.py` -> feature pipeline (sequential: ELO -> rolling stats -> h2h -> serve -> momentum -> advanced -> IBM) -> `build_feature_matrix()` (random p1/p2 swap to remove winner bias) -> CatBoost training with temporal split.

### Key Design Principle: No Data Leakage

Every feature function iterates chronologically and records values **before** updating accumulators. The model only sees past data. `build_feature_matrix()` randomly assigns winner/loser to p1/p2 to avoid label leakage. Train/test split is strictly temporal (train < 2025, test >= 2025).

### Source Layout

- **`build_db.py`** - Imports all CSVs into `tennis.db` (SQLite). Creates tables: matches (756K rows), players (70K), rankings (2M), name_aliases, tournaments. Run after any CSV update.
- **`tennis.db`** - Single-file SQLite database. Source of truth for reads. CSVs remain source of truth for writes.
- **`src/data_loader.py`** - Loads Sackmann CSVs from `data/`, parses dates, combines years
- **`src/features.py`** - Core feature engineering: ELO (overall + surface-specific with dynamic K), rolling win%, h2h, serve/return stats, momentum. Also `build_feature_matrix()` which assembles all features with the random p1/p2 swap
- **`src/advanced_features.py`** - Score-parsed features: tiebreak win%, comeback rate, dominance score, Elo slope, fatigue (games in last 7/14 days), venue win%
- **`src/ibm_features.py`** - Elo-derived pseudo-odds, surface-specific h2h, indoor flag, in-tournament momentum, seed differential
- **`src/rankings.py`** - WTA ranking system: official (52-week rolling), live (real-time with defending points), and Race (season-only). Contains `WTA_POINTS` table and `OFFICIAL_RANKING_20260316` from WTA PDF. Commands: `python src/rankings.py --view official|live|race`
- **`src/model.py`** - `FEATURE_COLS` (55 features), CatBoost training, evaluation, plotting. This is the authoritative feature list
- **`predict_miami.py`** - `PlayerStateTracker` rebuilds per-player state from enriched matches to predict hypothetical future matchups
- **`social/stats_engine.py`** - `WTAStatsEngine` class: queries historical data for stat posts (bagels, upsets, streaks, tiebreaks, etc.)
- **`social/match_post.py`** - Generates PNG post cards using matplotlib. Uses themes from `social/styles.py`
- **`social/update.py`** - Scrapes live rankings and tournament results via Firecrawl. Contains `NAME_ALIASES` for player name normalization and `TOURNAMENT_START_2026` for calendar dates.
- **`web/`** - Next.js dashboard (App Router, Tailwind CSS, SQLite via better-sqlite3)
- **`web/lib/db.ts`** - SQLite query layer for Next.js. Functions: `queryMatches()`, `findMatchById()`, `getYearStats()`, `playerMatches()`, `headToHead()`.

### Data

- `data/` is a git submodule pointing to the Sackmann `tennis_wta` repo (CC BY-NC-SA 4.0)
- CSV format: `wta_matches_{YYYY}.csv` (main draw), `wta_matches_qual_itf_{YYYY}.csv` (qualifying/ITF)
- Winner/loser columns use `w_`/`l_` prefixes for serve stats (e.g., `w_ace`, `l_svpt`, `w_1stWon`)
- Scraped 2025 data cached in `data/ta_cache/` and saved to `data/ta_2025_matches.csv`
- Live tournament data stored in `data/live/`
- `tennis.db` is the SQLite database built from all CSVs by `build_db.py`

### Tiebreak Score Convention

Sackmann CSV format for tiebreak sets (parenthetical = TB loser's points, always after the 7):
- `7-6(5)` - set winner won the tiebreak 7-5
- `6-7(5)` - set winner lost the tiebreak 5-7
- `6(X)-7` - NEVER used. Zero occurrences in Sackmann data. The score parser `_parse_score()` breaks on this format.
- `_flip_set()` in `update.py` produces `6-7(X)` when flipping TNNS-scraped scores.

### Feature Pipeline Execution Order

The pipeline steps in `run_pipeline.py` must run in this order because later steps depend on columns added by earlier ones:
1. `load_matches()` - base match data
2. `compute_elo()` - adds `winner_elo`, `loser_elo` (needed by IBM features)
3. `compute_rolling_win_pct()`
4. `compute_head_to_head()`
5. `compute_rolling_serve_stats()`
6. `compute_momentum()`
7. `compute_advanced_features()` - uses `winner_elo` from step 2
8. `compute_ibm_features()` - uses `winner_elo` from step 2
9. `build_feature_matrix()` - assembles all into model-ready DataFrame

### Model Details

- CatBoost classifier, 500 iterations, depth 6, learning rate 0.05
- 55 features (see `FEATURE_COLS` in `src/model.py`)
- Best results: ~67.35% accuracy, 0.738 AUC-ROC on 2025 holdout
- Categorical features handled natively by CatBoost: surface, round, tourney_level (integer-encoded)

### WTA Ranking System

Three ranking views in `src/rankings.py`:

1. **Official Ranking** (52-week rolling) - updates every Monday. Best 16 results from mandatory tournaments. Source: WTA PDF or scraped from live-tennis.eu. Stored in `rankings` table.
2. **Live Ranking** - official points adjusted in real-time: `official_pts - defending_pts + earned_pts`. Defending points are from the same tournament last year (matched by tourney_num from tourney_id).
3. **WTA Race** - season-only points (resets Jan 1). Computed from all match results in the current year. Determines WTA Finals qualification.

WTA Points by tournament level (WTA 1000 example): W=1000, F=650, SF=390, QF=215, R16=120, R32=65, R64=35, R128=10.

Tournament names differ between Sackmann ("Miami") and scraped data ("Miami Open"). The live ranking matches tournaments by the numeric ID in tourney_id (e.g., "2026-902" and "2025-902" both use "902" for Miami).

```bash
python src/rankings.py --view official --limit 20  # Monday ranking
python src/rankings.py --view live --limit 20      # Real-time
python src/rankings.py --view race --limit 20      # 2026 season
python src/rankings.py --import-march              # Import March 16 PDF data
```

### Name Normalization

1`NAME_ALIASES` in `social/update.py` maps scraped name variants to Sackmann canonical names:
- "Maria Camila Osorio Serrano" -> "Camila Osorio"
- "McCartney Kessler" -> "Mccartney Kessler"
- "Catherine McNally" / "Caty McNally" -> "Caty Mcnally"

Add new aliases here when TNNS/Firecrawl returns a name that does not match Sackmann's `wta_players.csv`.

### Tournament Dates

`TOURNAMENT_START_2026` in `social/update.py` maps tournament keys to actual start dates from the WTA calendar. Used instead of `datetime.now()` when merging scraped data into CSVs. Update this dict each year.

### Data Validation

After scraping, `update.py --verify` (or automatic post-scrape verification) checks every match for:
- Missing serve stats (w_ace is empty)
- Missing player ages (should auto-compute from wta_players.csv birthdates)
- Missing player IDs (name lookup failed, check NAME_ALIASES)
- Invalid scores (winner did not win 2 sets, unparseable format)
- Missing tiebreak detail (7-6 or 6-7 without parenthetical)

Verification runs automatically after `--tnns-match` scrapes. Run manually with:
```bash
python social/update.py --verify                              # All 2026 matches
python social/update.py --verify --live-tournament Miami      # Miami only
```

When issues are found, fix by:
1. Missing stats: re-scrape the match via `--tnns-match <ID>`
2. Missing ages: add birthdate to `wta_players.csv`, re-run age computation
3. Missing IDs: add name variant to `NAME_ALIASES` in `update.py`, re-scrape
4. Bad scores: manually correct in CSV, or delete row and re-scrape

### TNNS Scraper Known Issues

- Seeded player numbers (e.g., "2" for Swiatek) can leak into score parsing. The parser has a `p2_seed` phase and between-players seed detection to filter these out.
- The parser stops after one player wins 2 sets (best-of-3) to prevent phantom third sets from page garbage.
- Some TNNS pages fail to load ("No match data found"). Retry after a few minutes or with `--force`.
- Player ages and IDs are auto-computed during merge from `wta_players.csv`.

## Important Conventions

- Feature functions always take and return a `matches` DataFrame, adding new columns. They follow the pattern: iterate rows chronologically, record pre-match values, then update accumulators.
- Diff features use the convention `p1_value - p2_value`, where p1/p2 assignment is randomized per match.
- Missing serve stats are filled with WTA population averages defined in `SERVE_FILL` (`features.py`).
- Default data range starts at 1985 (reliable WTA data begins here).
- Social content scripts run from project root (`~/Documents/Tennis`), not from `social/`.
- The `social/` scripts use `sys.path.insert` to import from each other; they expect to be run from project root or from `social/` itself.
- After updating CSVs (scraping, manual edits), run `python build_db.py` to refresh `tennis.db`.
