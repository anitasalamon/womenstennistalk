# WomensTennisTalk — Stats Engine Guide

Quick reference for pulling interesting stats from 40+ years of WTA match data.

## CLI Commands

All commands are run from the project root:

```bash
cd ~/Documents/Tennis
```

### Core Stats

```bash
# No.1 streak leaderboard
python social/stats_engine.py --no1

# Player career titles (with surface/level breakdown)
python social/stats_engine.py --titles Sabalenka

# Head-to-head between two players
python social/stats_engine.py --h2h Sabalenka Rybakina

# Tournament history (most titles, recent finals)
python social/stats_engine.py --tournament "Miami"
python social/stats_engine.py --tournament "Roland Garros"

# Win streaks for a player
python social/stats_engine.py --streaks Swiatek

# Surface win% leaders (Hard/Clay/Grass)
python social/stats_engine.py --surface Clay

# Country records (highest ranked, most titles)
python social/stats_engine.py --country POL
```

### Bagels & Breadsticks

Who dishes out (and receives) the most 6-0 and 6-1 sets?

```bash
# All-time leaders
python social/stats_engine.py --bagels

# Since 2020
python social/stats_engine.py --bagels --year 2020

# At a specific tournament
python social/stats_engine.py --bagels --tournament Miami

# Combine filters
python social/stats_engine.py --bagels --tournament "Roland Garros" --year 2015
```

**Post ideas:** "Swiatek has dished out 87 bagels since 2020 — 50 more than any other player. Ruthless."

### Upset Index

Biggest ranking-gap upsets (top-10 player beaten by someone ranked 50+).

```bash
# Biggest upsets since 2000
python social/stats_engine.py --upsets

# At a specific tournament
python social/stats_engine.py --upsets --tournament Miami

# Since a specific year
python social/stats_engine.py --upsets --year 2020
```

**Post ideas:** "#934 Stephens d. #3 Kerber. A 931-position gap. The biggest upset in WTA 1000 history?"

### Tiebreak Specialists

Who's clutch when it matters most?

```bash
# All-time (min 20 tiebreaks)
python social/stats_engine.py --tiebreaks

# Modern era
python social/stats_engine.py --tiebreaks --year 2015
```

**Post ideas:** "Navratilova won 70% of her 253 career tiebreaks. No player with 100+ tiebreaks has a higher win rate. Ice."

### Tournament Consecutive Match Wins

Longest unbeaten runs at a specific tournament (across editions).

```bash
python social/stats_engine.py --tourney-streak Miami
python social/stats_engine.py --tourney-streak "Roland Garros"
python social/stats_engine.py --tourney-streak "Australian Open"
python social/stats_engine.py --tourney-streak Wimbledon
```

**Post ideas:** "Serena Williams won 23 consecutive matches at Miami (2012-16). No other player has more than 21. Fortress."

### Three-Set Warriors

Who wins when it goes the distance?

```bash
# All-time (min 30 three-set matches)
python social/stats_engine.py --three-set

# Modern era
python social/stats_engine.py --three-set --year 2010
```

**Post ideas:** "Evert won 77.9% of her three-set matches — 183 wins from 235 deciders. Graf at 77.1%. Mentality."

### Break Point Leaders

Conversion rate (how often you break) and save rate (how often you hold under pressure).

```bash
# Best at converting break points
python social/stats_engine.py --breakpoints conversion

# Best at saving break points
python social/stats_engine.py --breakpoints saved

# Modern era only
python social/stats_engine.py --breakpoints saved --year 2020
```

**Post ideas:** "Serena Williams saved 62.2% of break points faced across her career. Sabalenka is at 60.4% and climbing. Clutch."

### Weekly Post Ideas (auto-generated)

```bash
python social/stats_engine.py --report
```

Generates prioritized post ideas based on current date: active streaks, milestones, anniversaries, upcoming tournaments.

## Python API

For more control, use the engine directly:

```python
from social.stats_engine import WTAStatsEngine
engine = WTAStatsEngine(verbose=False)

# All methods return lists or dicts — easy to filter/combine
bagels = engine.bagel_tracker(min_year=2020, tourney_query='Miami')
upsets = engine.upset_index(tourney_query='Miami', loser_max_rank=5)
streaks = engine.tournament_consecutive_wins('Miami')
tiebreaks = engine.tiebreak_stats(min_year=2015, min_tiebreaks=10)
warriors = engine.deciding_set_record(min_year=2010, min_matches=20)
bp_conv = engine.break_point_leaders(stat='conversion', min_year=2020)
bp_save = engine.break_point_leaders(stat='saved', min_year=2020)
```

### Useful parameter overrides

| Parameter | What it does | Available on |
|---|---|---|
| `min_year` | Filter matches from this year onward | bagels, upsets, tiebreaks, three-set, breakpoints |
| `tourney_query` | Filter by tournament name | bagels, upsets |
| `top_n` | Number of results to return | all methods |
| `min_tiebreaks` | Minimum tiebreaks played to qualify | tiebreaks (default: 20) |
| `min_matches` | Minimum matches to qualify | three-set (30), breakpoints (50) |
| `loser_max_rank` | Max rank of upset victim | upsets (default: 10) |
| `winner_min_rank` | Min rank of upset winner | upsets (default: 50) |

## Generating Post Cards

Stats can be paired with `match_post.py` to generate visual cards:

```bash
# No.1 streak card
python social/match_post.py --stat no1

# Tournament preview card
python social/match_post.py --stat preview --event "Miami"

# Player breakthrough card
python social/match_post.py --stat breakthrough "Mboko" --rank 9

# With different themes
python social/match_post.py --stat no1 --theme editorial
python social/match_post.py --stat no1 --theme hard_court
```

### Player DNA — Multi-Axis Profiles

Build a 6-axis "fingerprint" for any player: Serve Power, Clutch, Surface Span, Stamina, Trajectory, Dominance. Shows percentile rank among peers + finds the most statistically similar player.

```bash
# Full DNA profile with peer comparison
python social/stats_engine.py --dna Sabalenka --year 2020
python social/stats_engine.py --dna Swiatek --year 2020
python social/stats_engine.py --dna Gauff

# All-time profile (no year filter)
python social/stats_engine.py --dna "Serena Williams"
```

**Post ideas:** "Sabalenka's DNA: 94th percentile serve power, 97th clutch, 78th surface span. Her closest statistical twin? Elena Rybakina. Data."

### Clutch Index — Pressure Performance

Composite ranking from tiebreak win%, decisive set win%, BP save%, and comeback rate. One number that captures who thrives under pressure.

```bash
python social/stats_engine.py --clutch
python social/stats_engine.py --clutch --year 2020
```

**Post ideas:** "Serena's clutch index since 2015: 61.5. Barty at 57.1. Gauff at 56.1. Nobody performs better when it matters most. Mentality."

### Surface Versatility

Who's equally dangerous on every surface vs. who's a one-surface specialist?

```bash
python social/stats_engine.py --versatility
python social/stats_engine.py --versatility --year 2015
```

**Post ideas:** "Since 2015, Rybakina's surface gap is just 3.3%: Hard 69.1%, Clay 72.4%, Grass 72.3%. No player with 300+ matches is more balanced. Chameleon."

### Form Divergence — Hot/Cold Tracker

Compares last 20 matches vs career win rate. Who's overperforming? Who's in freefall?

```bash
python social/stats_engine.py --form
python social/stats_engine.py --form --date 2026-03-20
```

**Post ideas:** "Venus Williams: career 73.3% win rate. Last 20 matches: 20.0%. A 53-point drop from her own baseline. LLLLWLLLLL. Twilight."

### Fatigue Intelligence

How does a player perform under different match loads (games in prior 14 days)?

```bash
python social/stats_engine.py --fatigue Swiatek
python social/stats_engine.py --fatigue Sabalenka
```

**Post ideas:** "Swiatek's win rate drops 7pp when she's played 60+ games in 14 days (87% fresh → 80% heavy). Sabalenka drops just 2pp. Different engines."

### Python API — New Methods

```python
from social.stats_engine import WTAStatsEngine
engine = WTAStatsEngine(verbose=False)

dna = engine.player_dna('Sabalenka', min_year=2020)
clutch = engine.clutch_index(min_year=2020)
versatility = engine.surface_versatility(min_year=2015)
form = engine.form_divergence(reference_date='2026-03-20')
fatigue = engine.fatigue_report('Swiatek')
```

## Content Workflow

1. **Find the stat:** Run a CLI command or use the Python API
2. **Verify it:** Cross-check with tennisabstract.com or miamiopen.com/records-stats
3. **Draft the post:** Use the tennis-social skill for @OptaAce-style copy
4. **Generate the card:** Use match_post.py if a visual card exists for that stat type
5. **Post it:** Pair the card image with the drafted text
