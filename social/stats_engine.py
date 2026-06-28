"""
WomensTennisTalk — Stats Engine
Automated, fact-checked WTA statistics from 40+ years of match data.

Usage:
    python stats_engine.py                      # Default: #1 leaderboard + weekly report
    python stats_engine.py --no1                # Consecutive weeks at #1 leaderboard
    python stats_engine.py --titles Sabalenka   # Career titles
    python stats_engine.py --h2h Sabalenka Rybakina
    python stats_engine.py --tournament "Indian Wells"
    python stats_engine.py --country CAN
    python stats_engine.py --report             # Full weekly post ideas
    python stats_engine.py --update             # Scrape live rankings + save

    # New stat commands
    python stats_engine.py --bagels                          # All-time bagel/breadstick leaders
    python stats_engine.py --bagels --year 2025              # 2025 season only
    python stats_engine.py --bagels --tournament Miami       # Miami bagels only
    python stats_engine.py --upsets                          # Biggest upsets since 2000
    python stats_engine.py --upsets --tournament Miami       # Miami upsets
    python stats_engine.py --tiebreaks                       # Tiebreak win % leaders
    python stats_engine.py --tiebreaks --year 2010           # Since 2010
    python stats_engine.py --tourney-streak Miami            # Consecutive wins at Miami
    python stats_engine.py --three-set                       # Deciding set win % leaders
    python stats_engine.py --breakpoints conversion          # BP conversion leaders
    python stats_engine.py --breakpoints saved               # BP save leaders
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import json
import os
import re
import argparse

DATA_DIR = Path(__file__).parent.parent / 'data'

# Historical #1 streaks predating rankings data (computerised rankings start 1984)
# Sources: WTA official records, ITF historical archives
HISTORICAL_NO1_STREAKS = [
    {'player_name': 'Chris Evert', 'weeks': 113,
     'start': '1975-11-03', 'end': '1977-12-26', 'is_active': False},
    {'player_name': 'Chris Evert', 'weeks': 76,
     'start': '1978-05-15', 'end': '1979-10-29', 'is_active': False},
    {'player_name': 'Martina Navratilova', 'weeks': 156,
     'start': '1982-06-14', 'end': '1985-06-09', 'is_active': False},
]

# Wikipedia-verified corrections for streaks where our data has missing ranking weeks
# Our data can under-count due to weeks where no ranking file entry exists
# Key: (player_name, approximate_weeks_in_data, start_year) -> wikipedia_weeks
# start_year disambiguates multiple streaks by the same player
STREAK_CORRECTIONS = {
    ('Steffi Graf', 87, 1993): 94,       # 1993-1995 streak: data has 87, Wikipedia says 94
    ('Serena Williams', 186, 2013): 186,  # already correct after rounding
}

# Streaks that Wikipedia lists but our rankings data misses entirely
# (e.g., gaps in data cause two sub-streaks instead of one)
MISSING_STREAKS = [
    {'player_name': 'Steffi Graf', 'weeks': 87,
     'start': '1995-06-12', 'end': '1997-01-20', 'is_active': False,
     'source': 'wikipedia'},
]

# Partial streaks from rankings data that overlap with historical records
# and should be suppressed (e.g., 1984 rankings start mid-streak)
SUPPRESS_PARTIAL_STREAKS = [
    ('Martina Navratilova', 75),  # 1984-1985: partial, covered by historical 156-week streak
]


class WTAStatsEngine:
    """Loads all WTA data and provides verified, post-worthy statistics."""

    def __init__(self, verbose=True, data_dir=None):
        self.verbose = verbose
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.matches = None
        self.rankings = None
        self.players = None
        self.id_to_name = {}
        self._load_data()

    def _log(self, msg):
        if self.verbose:
            print(f"[stats] {msg}")

    # ═════════════════════════════════════════════
    # Data Loading
    # ═════════════════════════════════════════════

    def _load_data(self):
        self._log("Loading WTA data...")
        self._load_matches()
        self._load_rankings()
        self._load_players()
        self._build_lookups()
        self._log(f"Loaded: {len(self.matches):,} matches | "
                  f"{len(self.rankings):,} ranking rows | "
                  f"{len(self.players):,} players")

    def _load_matches(self):
        files = sorted(self.data_dir.glob('wta_matches_[0-9]*.csv'))
        if not files:
            raise FileNotFoundError(f"No match files in {self.data_dir}")
        dfs = [pd.read_csv(f, low_memory=False) for f in files]
        self.matches = pd.concat(dfs, ignore_index=True)
        self.matches['tourney_date'] = pd.to_datetime(
            self.matches['tourney_date'], format='%Y%m%d', errors='coerce')
        self.matches['year'] = self.matches['tourney_date'].dt.year
        self.matches = self.matches.sort_values('tourney_date').reset_index(drop=True)

    def _load_rankings(self):
        files = sorted(self.data_dir.glob('wta_rankings_*.csv'))
        if not files:
            self._log("WARNING: No ranking files found")
            self.rankings = pd.DataFrame(columns=['ranking_date', 'rank', 'player', 'points'])
            return
        dfs = [pd.read_csv(f, low_memory=False) for f in files]
        self.rankings = pd.concat(dfs, ignore_index=True)
        self.rankings['ranking_date'] = pd.to_datetime(
            self.rankings['ranking_date'], format='%Y%m%d', errors='coerce')
        self.rankings = self.rankings.sort_values('ranking_date').reset_index(drop=True)

    def _load_players(self):
        pf = self.data_dir / 'wta_players.csv'
        self.players = pd.read_csv(pf) if pf.exists() else pd.DataFrame()

    def _build_lookups(self):
        if not self.players.empty:
            for _, r in self.players.iterrows():
                first = str(r.get('name_first', '')).strip()
                last = str(r.get('name_last', '')).strip()
                if first and last and first != 'nan':
                    self.id_to_name[int(r['player_id'])] = f"{first} {last}"
        for side in ('winner', 'loser'):
            sub = self.matches[[f'{side}_id', f'{side}_name']].dropna().drop_duplicates(f'{side}_id')
            for _, r in sub.iterrows():
                pid = int(r[f'{side}_id'])
                if pid not in self.id_to_name:
                    self.id_to_name[pid] = str(r[f'{side}_name'])

    def player_name(self, pid):
        return self.id_to_name.get(int(pid), f"ID:{pid}")

    def find_player(self, query):
        q = query.lower()
        results = [(pid, name) for pid, name in self.id_to_name.items()
                   if q in name.lower()]
        # Sort: prefer recent players (higher IDs = more recent registration)
        results.sort(key=lambda x: x[0], reverse=True)
        return results

    def get_player_id(self, query):
        results = self.find_player(query)
        return results[0][0] if results else None

    # ═════════════════════════════════════════════
    # #1 Rankings & Streaks
    # ═════════════════════════════════════════════

    def consecutive_weeks_at_no1(self, top_n=15, extend_with_matches=True,
                                  reference_date=None):
        """All-time consecutive weeks at #1 leaderboard.

        Combines rankings file data (1984-2024), historical pre-1984 records,
        and match-level rank data to extend active streaks beyond rankings files.
        """
        streaks = self._compute_no1_streaks_from_rankings()

        # Suppress partial streaks that overlap with historical records
        streaks = [s for s in streaks if
                   (s['player_name'], s['weeks']) not in
                   [(name, weeks) for name, weeks in SUPPRESS_PARTIAL_STREAKS]]

        # Apply Wikipedia-verified corrections for missing ranking weeks
        for s in streaks:
            start_year = s['start'].year if hasattr(s['start'], 'year') else None
            for (name, approx_weeks, corr_year), wiki_weeks in STREAK_CORRECTIONS.items():
                if (s['player_name'] == name and
                    abs(s['weeks'] - approx_weeks) <= 3 and
                    (corr_year is None or start_year == corr_year)):
                    s['weeks'] = wiki_weeks
                    break

        if extend_with_matches and streaks:
            last_ranking_date = self.rankings['ranking_date'].max()
            active = [s for s in streaks
                      if s['end'] >= last_ranking_date - timedelta(days=14)]
            if active:
                a = active[0]
                extra = self._extend_no1_with_match_data(
                    a['player_id'], last_ranking_date, reference_date)
                if extra > 0:
                    a['weeks'] += extra
                    a['is_active'] = True
                    if reference_date:
                        a['end'] = pd.Timestamp(reference_date)

        # Add historical pre-1984 streaks
        for h in HISTORICAL_NO1_STREAKS:
            already = any(s['player_name'] == h['player_name'] and
                          abs(s['weeks'] - h['weeks']) < 5 for s in streaks)
            if not already:
                streaks.append({
                    'player_id': None,
                    'player_name': h['player_name'],
                    'weeks': h['weeks'],
                    'start': pd.Timestamp(h['start']),
                    'end': pd.Timestamp(h['end']),
                    'is_active': False,
                    'source': 'historical',
                })

        # Add missing streaks that Wikipedia lists but our data misses
        for m in MISSING_STREAKS:
            already = any(s['player_name'] == m['player_name'] and
                          abs(s['weeks'] - m['weeks']) < 3 for s in streaks)
            if not already:
                streaks.append({
                    'player_id': None,
                    'player_name': m['player_name'],
                    'weeks': m['weeks'],
                    'start': pd.Timestamp(m['start']),
                    'end': pd.Timestamp(m['end']),
                    'is_active': False,
                    'source': 'wikipedia',
                })

        streaks.sort(key=lambda x: x['weeks'], reverse=True)
        return streaks[:top_n]

    def _compute_no1_streaks_from_rankings(self):
        no1 = self.rankings[self.rankings['rank'] == 1].copy()
        no1 = no1.sort_values('ranking_date')

        streaks = []
        curr_pid, curr_start, curr_weeks, prev_date = None, None, 0, None

        for _, row in no1.iterrows():
            pid = int(row['player'])
            date = row['ranking_date']

            if pid == curr_pid:
                gap = (date - prev_date).days
                # Bridge the COVID freeze (Mar-Aug 2020): no rankings published
                is_covid_gap = (pd.Timestamp('2020-02-01') <= prev_date <= pd.Timestamp('2020-04-01')
                                and pd.Timestamp('2020-07-01') <= date <= pd.Timestamp('2020-09-01'))
                if gap <= 21:
                    curr_weeks += max(1, round(gap / 7))
                elif is_covid_gap:
                    curr_weeks += 1  # Count the entry, not the freeze weeks
                else:
                    streaks.append(self._streak_dict(
                        curr_pid, curr_weeks, curr_start, prev_date))
                    curr_start, curr_weeks = date, 1
            else:
                if curr_pid is not None:
                    streaks.append(self._streak_dict(
                        curr_pid, curr_weeks, curr_start, prev_date))
                curr_pid, curr_start, curr_weeks = pid, date, 1
            prev_date = date

        if curr_pid is not None:
            streaks.append(self._streak_dict(
                curr_pid, curr_weeks, curr_start, prev_date))
        return streaks

    def _streak_dict(self, pid, weeks, start, end):
        return {
            'player_id': pid,
            'player_name': self.player_name(pid),
            'weeks': weeks,
            'start': start,
            'end': end,
            'is_active': False,
            'source': 'rankings',
        }

    def _extend_no1_with_match_data(self, player_id, after_date, reference_date=None):
        ref = pd.Timestamp(reference_date) if reference_date else pd.Timestamp.now()
        recent = self.matches[self.matches['tourney_date'] > after_date]
        if recent.empty:
            return 0

        as_winner = recent[recent['winner_id'] == player_id]['winner_rank']
        as_loser = recent[recent['loser_id'] == player_id]['loser_rank']
        all_ranks = pd.to_numeric(pd.concat([as_winner, as_loser]), errors='coerce').dropna()

        if all_ranks.empty:
            return 0
        if (all_ranks == 1).all():
            return max(0, (ref - after_date).days // 7)
        return 0

    def current_no1(self, reference_date=None):
        streaks = self.consecutive_weeks_at_no1(top_n=20, reference_date=reference_date)
        active = [s for s in streaks if s.get('is_active')]
        return active[0] if active else None

    # ═════════════════════════════════════════════
    # Career Titles
    # ═════════════════════════════════════════════

    def player_titles(self, name_or_id, surface=None, level=None):
        pid = name_or_id if isinstance(name_or_id, (int, float)) else self.get_player_id(name_or_id)
        if pid is None:
            return {'count': 0, 'titles': [], 'error': 'Player not found'}

        finals = self.matches[self.matches['round'] == 'F']
        won = finals[finals['winner_id'] == pid].copy()
        if surface:
            won = won[won['surface'] == surface]
        if level:
            won = won[won['tourney_level'] == level]

        titles = []
        for _, r in won.iterrows():
            titles.append({
                'tournament': r['tourney_name'],
                'date': r['tourney_date'],
                'year': int(r['year']) if pd.notna(r['year']) else None,
                'surface': r.get('surface'),
                'level': r.get('tourney_level'),
                'opponent': r.get('loser_name'),
                'score': r.get('score'),
            })

        by_surface = won.groupby('surface').size().to_dict() if not won.empty else {}
        by_level = won.groupby('tourney_level').size().to_dict() if not won.empty else {}

        return {
            'player_name': self.player_name(pid),
            'count': len(titles),
            'titles': sorted(titles, key=lambda x: x['date']),
            'by_surface': by_surface,
            'by_level': by_level,
        }

    # ═════════════════════════════════════════════
    # Head to Head
    # ═════════════════════════════════════════════

    def h2h(self, player1, player2, surface=None):
        p1 = player1 if isinstance(player1, (int, float)) else self.get_player_id(player1)
        p2 = player2 if isinstance(player2, (int, float)) else self.get_player_id(player2)
        if not p1 or not p2:
            return {'error': 'Player not found'}

        m1 = (self.matches['winner_id'] == p1) & (self.matches['loser_id'] == p2)
        m2 = (self.matches['winner_id'] == p2) & (self.matches['loser_id'] == p1)
        if surface:
            m1 &= (self.matches['surface'] == surface)
            m2 &= (self.matches['surface'] == surface)

        p1w = self.matches[m1]
        p2w = self.matches[m2]
        all_h2h = pd.concat([p1w, p2w]).sort_values('tourney_date')

        matches = []
        for _, r in all_h2h.iterrows():
            matches.append({
                'date': r['tourney_date'],
                'tournament': r['tourney_name'],
                'round': r['round'],
                'surface': r['surface'],
                'winner': r['winner_name'],
                'score': r['score'],
            })

        return {
            'player1': self.player_name(p1),
            'player2': self.player_name(p2),
            'p1_wins': len(p1w),
            'p2_wins': len(p2w),
            'surface': surface,
            'matches': matches,
        }

    # ═════════════════════════════════════════════
    # Win Streaks
    # ═════════════════════════════════════════════

    def win_streaks(self, name_or_id=None, min_streak=10):
        if name_or_id:
            pid = name_or_id if isinstance(name_or_id, (int, float)) else self.get_player_id(name_or_id)
            return self._player_win_streaks(pid)

        all_streaks = []
        top_players = self.matches['winner_id'].value_counts().head(200).index
        for pid in top_players:
            for s in self._player_win_streaks(pid):
                if s['length'] >= min_streak:
                    all_streaks.append(s)
        all_streaks.sort(key=lambda x: x['length'], reverse=True)
        return all_streaks[:20]

    def _player_win_streaks(self, pid):
        wins = self.matches[self.matches['winner_id'] == pid][['tourney_date', 'tourney_name']].copy()
        losses = self.matches[self.matches['loser_id'] == pid][['tourney_date', 'tourney_name']].copy()
        wins['result'] = 'W'
        losses['result'] = 'L'
        combined = pd.concat([wins, losses]).sort_values('tourney_date')

        streaks = []
        length, start = 0, None
        for _, r in combined.iterrows():
            if r['result'] == 'W':
                if length == 0:
                    start = r['tourney_date']
                length += 1
            else:
                if length > 0:
                    streaks.append({
                        'player_id': pid, 'player_name': self.player_name(pid),
                        'length': length, 'start': start,
                        'end': r['tourney_date'], 'is_active': False,
                    })
                length = 0
        if length > 0:
            streaks.append({
                'player_id': pid, 'player_name': self.player_name(pid),
                'length': length, 'start': start,
                'end': combined.iloc[-1]['tourney_date'], 'is_active': True,
            })
        streaks.sort(key=lambda x: x['length'], reverse=True)
        return streaks

    # ═════════════════════════════════════════════
    # Tournament History
    # ═════════════════════════════════════════════

    # Tournaments that changed names but are the same event
    # Each entry: list of (pattern, exclude_pattern, min_year) tuples
    TOURNAMENT_ALIASES = {
        'miami': [('miami', 'miami beach', None), ('key biscayne', 'key biscayne 2', 1985)],
        'indian wells': [('indian wells', None, None)],
        'australian open': [('australian open', None, None)],
        'roland garros': [('roland garros', None, None), ('french open', None, None)],
        'us open': [('us open', None, None)],
        'wimbledon': [('wimbledon', None, None)],
        'beijing': [('beijing', None, None), ('china open', None, None)],
        'rome': [('rome', None, None), ('italian open', None, None)],
        'madrid': [('madrid', None, None)],
        'doha': [('doha', None, None), ('qatar', None, None)],
    }

    def tournament_history(self, tourney_query, top_n=10):
        q = tourney_query.lower()
        # Check if this tournament has historical aliases
        alias_rules = self.TOURNAMENT_ALIASES.get(q)
        if alias_rules:
            def _match_row(row):
                name = row.get('tourney_name')
                if pd.isna(name):
                    return False
                n = str(name).lower()
                year = row['tourney_date'].year if pd.notna(row.get('tourney_date')) else None
                for pattern, exclude, min_year in alias_rules:
                    if pattern in n:
                        if exclude and exclude in n:
                            continue
                        if min_year and year and year < min_year:
                            continue
                        return True
                return False
            mask = self.matches.apply(_match_row, axis=1)
        else:
            mask = self.matches['tourney_name'].str.lower().str.contains(q, na=False)
        t_matches = self.matches[mask]
        if t_matches.empty:
            return {'error': f'No matches for "{tourney_query}"'}

        finals = t_matches[t_matches['round'] == 'F']
        title_counts = finals['winner_name'].value_counts().head(top_n)
        youngest = finals.dropna(subset=['winner_age']).nsmallest(5, 'winner_age')[
            ['tourney_date', 'tourney_name', 'winner_name', 'winner_age', 'score']]
        recent = finals.nlargest(5, 'tourney_date')[
            ['tourney_date', 'winner_name', 'loser_name', 'score']]

        return {
            'tournament': tourney_query,
            'total_editions': finals['tourney_date'].dt.year.nunique(),
            'most_titles': title_counts.to_dict(),
            'youngest_winners': youngest.to_dict('records'),
            'recent_finals': recent.to_dict('records'),
        }

    # ═════════════════════════════════════════════
    # Country Records
    # ═════════════════════════════════════════════

    def country_records(self, country_code):
        cc = country_code.upper()
        rw = self.matches[self.matches['winner_ioc'] == cc][
            ['winner_id', 'winner_name', 'winner_rank']].rename(
            columns={'winner_id': 'id', 'winner_name': 'name', 'winner_rank': 'rank'})
        rl = self.matches[self.matches['loser_ioc'] == cc][
            ['loser_id', 'loser_name', 'loser_rank']].rename(
            columns={'loser_id': 'id', 'loser_name': 'name', 'loser_rank': 'rank'})
        all_ranks = pd.concat([rw, rl])
        best = all_ranks.groupby('name')['rank'].min().sort_values()

        finals = self.matches[self.matches['round'] == 'F']
        titles = finals[finals['winner_ioc'] == cc].groupby(
            'winner_name').size().sort_values(ascending=False)
        gs = finals[(finals['winner_ioc'] == cc) & (finals['tourney_level'] == 'G')]

        return {
            'country': cc,
            'highest_ranked': best.head(10).to_dict(),
            'most_titles': titles.head(10).to_dict(),
            'grand_slam_titles': gs[
                ['tourney_date', 'winner_name', 'tourney_name', 'score']
            ].to_dict('records'),
        }

    # ═════════════════════════════════════════════
    # Surface Specialists
    # ═════════════════════════════════════════════

    def surface_leaders(self, surface, min_matches=50, years=None):
        df = self.matches[self.matches['surface'] == surface]
        if years:
            df = df[df['year'].isin(years)]

        wins = df.groupby('winner_id').size()
        losses = df.groupby('loser_id').size()
        total = wins.add(losses, fill_value=0)
        pct = wins.div(total).dropna()
        pct = pct[total >= min_matches].sort_values(ascending=False)

        return [{'player_name': self.player_name(pid),
                 'win_pct': round(p * 100, 1),
                 'wins': int(wins.get(pid, 0)),
                 'total': int(total[pid])}
                for pid, p in pct.head(15).items()]

    # ═════════════════════════════════════════════
    # Comeback Wins
    # ═════════════════════════════════════════════

    def comeback_wins(self, name_or_id=None, min_year=2000):
        df = self.matches[self.matches['year'] >= min_year].copy()
        if name_or_id:
            pid = name_or_id if isinstance(name_or_id, (int, float)) else self.get_player_id(name_or_id)
            df = df[df['winner_id'] == pid]

        results = []
        for _, r in df.iterrows():
            score = str(r.get('score', ''))
            sets = score.split()
            if len(sets) >= 2:
                try:
                    parts = re.split(r'[-()]', sets[0])
                    w, l = int(parts[0]), int(parts[1])
                    if l > w:
                        results.append({
                            'date': r['tourney_date'],
                            'tournament': r['tourney_name'],
                            'round': r['round'],
                            'winner': r['winner_name'],
                            'loser': r['loser_name'],
                            'score': score,
                        })
                except (ValueError, IndexError):
                    continue

        return {
            'count': len(results),
            'recent': sorted(results, key=lambda x: x['date'], reverse=True)[:10],
        }

    # ═════════════════════════════════════════════
    # Age Records
    # ═════════════════════════════════════════════

    def age_records(self, record_type='youngest_champion', level=None):
        finals = self.matches[self.matches['round'] == 'F'].copy()
        if level:
            finals = finals[finals['tourney_level'] == level]

        if record_type == 'youngest_champion':
            df = finals.dropna(subset=['winner_age']).nsmallest(15, 'winner_age')
        elif record_type == 'oldest_champion':
            df = finals.dropna(subset=['winner_age']).nlargest(15, 'winner_age')
        else:
            return []

        return df[['tourney_date', 'tourney_name', 'winner_name',
                    'winner_age', 'score']].to_dict('records')

    # ═════════════════════════════════════════════
    # Calendar & History
    # ═════════════════════════════════════════════

    def current_tournaments(self, date=None):
        d = pd.Timestamp(date) if date else pd.Timestamp.now()
        window = timedelta(days=7)
        nearby = self.matches[
            (self.matches['tourney_date'] >= d - window) &
            (self.matches['tourney_date'] <= d + window)]
        if nearby.empty:
            return []
        return nearby.groupby(['tourney_name', 'tourney_id']).agg({
            'tourney_date': 'first', 'surface': 'first',
            'tourney_level': 'first', 'draw_size': 'first',
        }).reset_index().to_dict('records')

    def on_this_week(self, date=None, window_days=3):
        d = pd.Timestamp(date) if date else pd.Timestamp.now()
        month, day = d.month, d.day

        finals = self.matches[self.matches['round'] == 'F'].copy()
        finals['month'] = finals['tourney_date'].dt.month
        finals['day'] = finals['tourney_date'].dt.day
        nearby = finals[
            (finals['month'] == month) &
            (finals['day'] >= day - window_days) &
            (finals['day'] <= day + window_days)]

        events = []
        for _, r in nearby.iterrows():
            events.append({
                'date': r['tourney_date'], 'year': int(r['year']),
                'tournament': r['tourney_name'],
                'winner': r['winner_name'], 'loser': r['loser_name'],
                'score': r['score'], 'surface': r['surface'],
            })
        return sorted(events, key=lambda x: x['date'], reverse=True)

    # ═════════════════════════════════════════════
    # Bagel & Breadstick Tracker
    # ═════════════════════════════════════════════

    def bagel_tracker(self, min_year=None, top_n=15, tourney_query=None):
        """Track 6-0 (bagels) and 6-1 (breadsticks) sets dealt and received.

        Returns dict with 'dealt' and 'received' leaderboards.
        Each entry: player_name, bagels, breadsticks, total, matches.
        """
        df = self.matches.copy()
        if min_year:
            df = df[df['year'] >= min_year]
        if tourney_query:
            q = tourney_query.lower()
            alias_rules = self.TOURNAMENT_ALIASES.get(q)
            if alias_rules:
                def _match(row):
                    name = row.get('tourney_name')
                    if pd.isna(name):
                        return False
                    n = str(name).lower()
                    yr = row['tourney_date'].year if pd.notna(row.get('tourney_date')) else None
                    for pattern, exclude, min_yr in alias_rules:
                        if pattern in n:
                            if exclude and exclude in n:
                                continue
                            if min_yr and yr and yr < min_yr:
                                continue
                            return True
                    return False
                df = df[df.apply(_match, axis=1)]
            else:
                df = df[df['tourney_name'].str.lower().str.contains(q, na=False)]

        # Parse scores for bagels and breadsticks
        dealt = {}   # player_id -> {bagels, breadsticks}
        received = {}

        for _, row in df.iterrows():
            score = str(row.get('score', ''))
            if not score or score == 'nan':
                continue
            wid, lid = row['winner_id'], row['loser_id']
            if pd.isna(wid) or pd.isna(lid):
                continue
            sets = score.split()
            for s in sets:
                s_clean = re.sub(r'\(.*?\)', '', s).strip()
                parts = s_clean.split('-')
                if len(parts) != 2:
                    continue
                try:
                    a, b = int(parts[0]), int(parts[1])
                except ValueError:
                    continue
                # Winner won this set (a > b) or lost it (b > a)
                if a == 6 and b == 0:
                    dealt.setdefault(wid, {'bagels': 0, 'breadsticks': 0})['bagels'] += 1
                    received.setdefault(lid, {'bagels': 0, 'breadsticks': 0})['bagels'] += 1
                elif a == 6 and b == 1:
                    dealt.setdefault(wid, {'bagels': 0, 'breadsticks': 0})['breadsticks'] += 1
                    received.setdefault(lid, {'bagels': 0, 'breadsticks': 0})['breadsticks'] += 1
                elif b == 6 and a == 0:
                    dealt.setdefault(lid, {'bagels': 0, 'breadsticks': 0})['bagels'] += 1
                    received.setdefault(wid, {'bagels': 0, 'breadsticks': 0})['bagels'] += 1
                elif b == 6 and a == 1:
                    dealt.setdefault(lid, {'bagels': 0, 'breadsticks': 0})['breadsticks'] += 1
                    received.setdefault(wid, {'bagels': 0, 'breadsticks': 0})['breadsticks'] += 1

        def _to_list(d):
            items = []
            for pid, counts in d.items():
                total = counts['bagels'] + counts['breadsticks']
                items.append({
                    'player_name': self.player_name(pid),
                    'player_id': pid,
                    'bagels': counts['bagels'],
                    'breadsticks': counts['breadsticks'],
                    'total': total,
                })
            return sorted(items, key=lambda x: (x['bagels'], x['total']), reverse=True)[:top_n]

        return {'dealt': _to_list(dealt), 'received': _to_list(received)}

    # ═════════════════════════════════════════════
    # Upset Index
    # ═════════════════════════════════════════════

    def upset_index(self, min_year=2000, top_n=20, tourney_query=None,
                    loser_max_rank=10, winner_min_rank=50):
        """Find biggest upsets by ranking differential.

        Default: top-10 player beaten by someone ranked 50+.
        Returns list sorted by rank gap (biggest upsets first).
        """
        df = self.matches[self.matches['year'] >= min_year].copy()
        if tourney_query:
            q = tourney_query.lower()
            alias_rules = self.TOURNAMENT_ALIASES.get(q)
            if alias_rules:
                def _match(row):
                    name = row.get('tourney_name')
                    if pd.isna(name):
                        return False
                    n = str(name).lower()
                    yr = row['tourney_date'].year if pd.notna(row.get('tourney_date')) else None
                    for pattern, exclude, min_yr in alias_rules:
                        if pattern in n:
                            if exclude and exclude in n:
                                continue
                            if min_yr and yr and yr < min_yr:
                                continue
                            return True
                    return False
                df = df[df.apply(_match, axis=1)]
            else:
                df = df[df['tourney_name'].str.lower().str.contains(q, na=False)]

        # Filter: loser was top-ranked, winner was lower-ranked
        upsets = df.dropna(subset=['winner_rank', 'loser_rank']).copy()
        upsets = upsets[
            (upsets['loser_rank'] <= loser_max_rank) &
            (upsets['winner_rank'] >= winner_min_rank)
        ].copy()
        upsets['rank_gap'] = upsets['winner_rank'] - upsets['loser_rank']

        results = []
        for _, r in upsets.nlargest(top_n, 'rank_gap').iterrows():
            results.append({
                'date': r['tourney_date'],
                'tournament': r['tourney_name'],
                'round': r['round'],
                'winner': r['winner_name'],
                'winner_rank': int(r['winner_rank']),
                'loser': r['loser_name'],
                'loser_rank': int(r['loser_rank']),
                'rank_gap': int(r['rank_gap']),
                'score': r['score'],
                'surface': r['surface'],
            })
        return results

    # ═════════════════════════════════════════════
    # Tiebreak Specialists
    # ═════════════════════════════════════════════

    def tiebreak_stats(self, min_tiebreaks=20, min_year=None, top_n=15):
        """Tiebreak win/loss records — who's clutch under pressure?

        Parses scores for 7-6 and 6-7 sets.
        Returns list sorted by tiebreak win percentage.
        """
        df = self.matches.copy()
        if min_year:
            df = df[df['year'] >= min_year]

        tb_wins = {}   # player_id -> count
        tb_losses = {}

        for _, row in df.iterrows():
            score = str(row.get('score', ''))
            if not score or score == 'nan' or '7-6' not in score and '6-7' not in score:
                continue
            wid, lid = row['winner_id'], row['loser_id']
            if pd.isna(wid) or pd.isna(lid):
                continue
            sets = score.split()
            for s in sets:
                s_clean = re.sub(r'\(.*?\)', '', s).strip()
                if s_clean == '7-6':
                    tb_wins[wid] = tb_wins.get(wid, 0) + 1
                    tb_losses[lid] = tb_losses.get(lid, 0) + 1
                elif s_clean == '6-7':
                    tb_wins[lid] = tb_wins.get(lid, 0) + 1
                    tb_losses[wid] = tb_losses.get(wid, 0) + 1

        all_pids = set(tb_wins.keys()) | set(tb_losses.keys())
        results = []
        for pid in all_pids:
            w = tb_wins.get(pid, 0)
            l = tb_losses.get(pid, 0)
            total = w + l
            if total < min_tiebreaks:
                continue
            results.append({
                'player_name': self.player_name(pid),
                'player_id': pid,
                'tb_won': w,
                'tb_lost': l,
                'tb_total': total,
                'tb_win_pct': round(w / total * 100, 1),
            })
        return sorted(results, key=lambda x: x['tb_win_pct'], reverse=True)[:top_n]

    # ═════════════════════════════════════════════
    # Tournament Consecutive Match Wins
    # ═════════════════════════════════════════════

    def tournament_consecutive_wins(self, tourney_query, top_n=10):
        """Longest consecutive match win streaks at a specific tournament.

        Tracks across editions — e.g., winning 3 straight titles = ~21 wins.
        """
        q = tourney_query.lower()
        alias_rules = self.TOURNAMENT_ALIASES.get(q)
        if alias_rules:
            def _match(row):
                name = row.get('tourney_name')
                if pd.isna(name):
                    return False
                n = str(name).lower()
                yr = row['tourney_date'].year if pd.notna(row.get('tourney_date')) else None
                for pattern, exclude, min_yr in alias_rules:
                    if pattern in n:
                        if exclude and exclude in n:
                            continue
                        if min_yr and yr and yr < min_yr:
                            continue
                        return True
                return False
            mask = self.matches.apply(_match, axis=1)
        else:
            mask = self.matches['tourney_name'].str.lower().str.contains(q, na=False)
        t_matches = self.matches[mask].sort_values('tourney_date')
        if t_matches.empty:
            return []

        # Build per-player timeline of wins/losses at this tournament
        player_results = {}  # pid -> [(date, 'W'/'L'), ...]
        for _, r in t_matches.iterrows():
            d = r['tourney_date']
            wid, lid = r['winner_id'], r['loser_id']
            player_results.setdefault(wid, []).append((d, 'W', r['tourney_date'].year))
            player_results.setdefault(lid, []).append((d, 'L', r['tourney_date'].year))

        streaks = []
        for pid, timeline in player_results.items():
            timeline.sort(key=lambda x: x[0])
            best_streak = 0
            current_streak = 0
            streak_start_year = None
            streak_end_year = None
            best_start = None
            best_end = None
            for date, result, year in timeline:
                if result == 'W':
                    if current_streak == 0:
                        streak_start_year = year
                    current_streak += 1
                    streak_end_year = year
                    if current_streak > best_streak:
                        best_streak = current_streak
                        best_start = streak_start_year
                        best_end = streak_end_year
                else:
                    current_streak = 0
            # Check if streak is still active (last result was a win)
            is_active = timeline[-1][1] == 'W' and current_streak == best_streak
            if best_streak >= 5:
                streaks.append({
                    'player_name': self.player_name(pid),
                    'player_id': pid,
                    'consecutive_wins': best_streak,
                    'start_year': best_start,
                    'end_year': best_end,
                    'is_active': is_active,
                })

        return sorted(streaks, key=lambda x: x['consecutive_wins'], reverse=True)[:top_n]

    # ═════════════════════════════════════════════
    # Three-Set Warriors (Deciding Set Win Rate)
    # ═════════════════════════════════════════════

    def deciding_set_record(self, min_matches=30, min_year=None, top_n=15):
        """Win rate in matches that go to a deciding set (3rd set in best-of-3).

        Who's mentally toughest when it goes the distance?
        """
        df = self.matches[self.matches['best_of'] == 3].copy()
        if min_year:
            df = df[df['year'] >= min_year]

        three_setters = []
        for _, row in df.iterrows():
            score = str(row.get('score', ''))
            if not score or score == 'nan':
                continue
            sets = score.split()
            if len(sets) == 3:
                three_setters.append(row)

        if not three_setters:
            return []
        df3 = pd.DataFrame(three_setters)

        wins = df3.groupby('winner_id').size()
        losses = df3.groupby('loser_id').size()
        total = wins.add(losses, fill_value=0)
        pct = wins.div(total).dropna()
        pct = pct[total >= min_matches].sort_values(ascending=False)

        return [{'player_name': self.player_name(pid),
                 'player_id': pid,
                 'three_set_wins': int(wins.get(pid, 0)),
                 'three_set_losses': int(losses.get(pid, 0) if pid in losses else 0),
                 'three_set_total': int(total[pid]),
                 'win_pct': round(p * 100, 1)}
                for pid, p in pct.head(top_n).items()]

    # ═════════════════════════════════════════════
    # Break Point Conversion & Save Leaders
    # ═════════════════════════════════════════════

    def break_point_leaders(self, min_matches=50, min_year=None, top_n=15,
                            stat='conversion'):
        """Break point conversion or save percentage leaders.

        stat='conversion': best at converting break opportunities
        stat='saved': best at saving break points faced
        """
        df = self.matches.dropna(subset=['w_bpFaced', 'w_bpSaved']).copy()
        if min_year:
            df = df[df['year'] >= min_year]

        player_stats = {}
        for _, row in df.iterrows():
            wid, lid = row['winner_id'], row['loser_id']

            # Winner's save stats
            w_faced = row.get('w_bpFaced', 0)
            w_saved = row.get('w_bpSaved', 0)
            if w_faced and not pd.isna(w_faced) and w_faced > 0:
                s = player_stats.setdefault(wid, {'bp_faced': 0, 'bp_saved': 0,
                                                   'bp_chances': 0, 'bp_converted': 0,
                                                   'matches': 0})
                s['bp_faced'] += int(w_faced)
                s['bp_saved'] += int(w_saved)
                s['matches'] += 1

            # Loser's save stats
            l_faced = row.get('l_bpFaced', 0)
            l_saved = row.get('l_bpSaved', 0)
            if l_faced and not pd.isna(l_faced) and l_faced > 0:
                s = player_stats.setdefault(lid, {'bp_faced': 0, 'bp_saved': 0,
                                                   'bp_chances': 0, 'bp_converted': 0,
                                                   'matches': 0})
                s['bp_faced'] += int(l_faced)
                s['bp_saved'] += int(l_saved)
                s['matches'] += 1

            # Conversion: winner had chances on loser's serve
            if l_faced and not pd.isna(l_faced) and l_faced > 0:
                converted = int(l_faced) - int(l_saved)
                s = player_stats.setdefault(wid, {'bp_faced': 0, 'bp_saved': 0,
                                                   'bp_chances': 0, 'bp_converted': 0,
                                                   'matches': 0})
                s['bp_chances'] += int(l_faced)
                s['bp_converted'] += converted

            if w_faced and not pd.isna(w_faced) and w_faced > 0:
                converted = int(w_faced) - int(w_saved)
                s = player_stats.setdefault(lid, {'bp_faced': 0, 'bp_saved': 0,
                                                   'bp_chances': 0, 'bp_converted': 0,
                                                   'matches': 0})
                s['bp_chances'] += int(w_faced)
                s['bp_converted'] += converted

        results = []
        for pid, s in player_stats.items():
            if s['matches'] < min_matches:
                continue
            if stat == 'saved' and s['bp_faced'] > 0:
                pct = s['bp_saved'] / s['bp_faced'] * 100
                results.append({
                    'player_name': self.player_name(pid),
                    'bp_saved': s['bp_saved'],
                    'bp_faced': s['bp_faced'],
                    'save_pct': round(pct, 1),
                    'matches': s['matches'],
                })
            elif stat == 'conversion' and s['bp_chances'] > 0:
                pct = s['bp_converted'] / s['bp_chances'] * 100
                results.append({
                    'player_name': self.player_name(pid),
                    'bp_converted': s['bp_converted'],
                    'bp_chances': s['bp_chances'],
                    'conversion_pct': round(pct, 1),
                    'matches': s['matches'],
                })

        sort_key = 'save_pct' if stat == 'saved' else 'conversion_pct'
        return sorted(results, key=lambda x: x[sort_key], reverse=True)[:top_n]

    # ═════════════════════════════════════════════
    # Live Data Scraping (Firecrawl)
    # ═════════════════════════════════════════════

    def scrape_live_rankings(self, save_path=None):
        """Scrape current WTA live rankings from live-tennis.eu.

        Requires FIRECRAWL_API_KEY environment variable.
        Returns list of dicts with rank, name, country, points.
        """
        api_key = os.environ.get('FIRECRAWL_API_KEY')
        if not api_key:
            self._log("Set FIRECRAWL_API_KEY env var to enable live scraping")
            return None

        try:
            import requests
        except ImportError:
            self._log("pip install requests for scraping support")
            return None

        self._log("Scraping live rankings from live-tennis.eu...")
        resp = requests.post(
            'https://api.firecrawl.dev/v1/scrape',
            headers={'Authorization': f'Bearer {api_key}',
                     'Content-Type': 'application/json'},
            json={'url': 'https://live-tennis.eu/en/wta-live-ranking',
                  'formats': ['markdown'], 'waitFor': 3000},
            timeout=30)

        if resp.status_code != 200:
            self._log(f"Firecrawl error: {resp.status_code}")
            return None

        data = resp.json()
        if not data.get('success'):
            self._log(f"Scrape failed: {data}")
            return None

        rankings = self._parse_live_rankings(data['data']['markdown'])
        self._log(f"Scraped {len(rankings)} players")

        if save_path:
            pd.DataFrame(rankings).to_csv(save_path, index=False)
            self._log(f"Saved to {save_path}")

        return rankings

    def _parse_live_rankings(self, markdown):
        """Parse live-tennis.eu ranking markdown into structured data."""
        rankings = []
        for line in markdown.split('\n'):
            line = line.strip()
            if not line.startswith('|'):
                continue
            cells = [c.strip() for c in line.split('|')]
            cells = [c for c in cells if c]
            if len(cells) < 6:
                continue
            try:
                rank = int(cells[0])
                name = cells[2].strip()
                if not name or name == '**Player**':
                    continue
                age = cells[3].strip()
                country = cells[4].strip()
                pts = cells[5].strip().replace(',', '')
                rankings.append({
                    'rank': rank,
                    'player_name': name,
                    'age': int(age) if age.isdigit() else None,
                    'country': country,
                    'points': int(pts) if pts.isdigit() else None,
                })
            except (ValueError, IndexError):
                continue
        return rankings

    def scrape_tournament(self, tournament_key, year=2026):
        """Scrape tournament results from tennisabstract.com via Firecrawl.

        Args:
            tournament_key: e.g. 'WTAIndianWells', 'WTAMiami', 'WTAAustralianOpen'
            year: Tournament year

        Returns list of parsed match dicts, or None on failure.
        """
        api_key = os.environ.get('FIRECRAWL_API_KEY')
        if not api_key:
            self._log("Set FIRECRAWL_API_KEY env var to enable scraping")
            return None

        try:
            import requests
        except ImportError:
            self._log("pip install requests for scraping support")
            return None

        url = f"https://www.tennisabstract.com/current/{year}{tournament_key}.html"
        self._log(f"Scraping {url}...")
        resp = requests.post(
            'https://api.firecrawl.dev/v1/scrape',
            headers={'Authorization': f'Bearer {api_key}',
                     'Content-Type': 'application/json'},
            json={'url': url, 'formats': ['markdown'], 'waitFor': 3000},
            timeout=30)

        if resp.status_code != 200:
            self._log(f"Firecrawl error: {resp.status_code}")
            return None

        data = resp.json()
        if not data.get('success'):
            self._log(f"Scrape failed: {data}")
            return None

        matches = self._parse_ta_tournament(data['data']['markdown'])
        self._log(f"Parsed {len(matches)} matches from {tournament_key}")
        return matches

    def _parse_ta_tournament(self, markdown):
        """Parse tennisabstract tournament page markdown into match records."""
        matches = []
        round_map = {'F': 'F', 'SF': 'SF', 'QF': 'QF',
                     'R4': 'R16', 'R3': 'R32', 'R2': 'R64', 'R1': 'R128'}

        # Results are on one line separated by <br> tags
        text = markdown.replace('<br>', '\n')
        for line in text.split('\n'):
            line = line.strip()
            # Pattern: "F: (1) [Name](url) (IOC) [d.](url) (3) [Name](url) (IOC) 36 63 76(6)"
            m = re.match(
                r'(F|SF|QF|R[1-4]):\s+'
                r'(?:\((\d+|Q|WC|LL|SE)\)\s+)?'
                r'\[([^\]]+)\]\([^)]+\)\s+'
                r'\(([A-Z]{3})\)\s+'
                r'\[?d\.?\]?\(?[^)]*\)?\s+'
                r'(?:\((\d+|Q|WC|LL|SE)\)\s+)?'
                r'\[([^\]]+)\]\([^)]+\)\s+'
                r'\(([A-Z]{3})\)\s+'
                r'(.+)$',
                line)

            if m:
                score = self._convert_ta_score(m.group(8).strip())
                matches.append({
                    'round': round_map.get(m.group(1), m.group(1)),
                    'winner_seed': m.group(2),
                    'winner_name': m.group(3),
                    'winner_ioc': m.group(4),
                    'loser_seed': m.group(5),
                    'loser_name': m.group(6),
                    'loser_ioc': m.group(7),
                    'score': score,
                })
        return matches

    @staticmethod
    def _convert_ta_score(raw):
        """Convert tennisabstract compact score to standard format.
        '36 63 76(6)' -> '3-6 6-3 7-6(6)'
        """
        parts = raw.split()
        result = []
        for p in parts:
            if p in ('RET', 'W/O', 'DEF', 'Def.'):
                result.append(p)
            elif re.match(r'^\d{2}(\(\d+\))?$', p):
                formatted = f"{p[0]}-{p[1]}"
                if len(p) > 2:
                    formatted += p[2:]
                result.append(formatted)
            else:
                result.append(p)
        return ' '.join(result)

    def discover_wta_tournaments(self, year=2026):
        """Scrape tennisabstract homepage to find current/recent WTA tournaments.

        Returns list of tournament keys (e.g., 'WTAIndianWells').
        """
        api_key = os.environ.get('FIRECRAWL_API_KEY')
        if not api_key:
            self._log("Set FIRECRAWL_API_KEY env var")
            return []

        try:
            import requests
        except ImportError:
            return []

        self._log("Discovering WTA tournaments from tennisabstract.com...")
        resp = requests.post(
            'https://api.firecrawl.dev/v1/scrape',
            headers={'Authorization': f'Bearer {api_key}',
                     'Content-Type': 'application/json'},
            json={'url': 'https://www.tennisabstract.com/',
                  'formats': ['markdown'], 'waitFor': 3000},
            timeout=30)

        if resp.status_code != 200 or not resp.json().get('success'):
            return []

        md = resp.json()['data']['markdown']
        # Find tournament links like /current/2026WTAIndianWells.html
        keys = re.findall(
            rf'/current/{year}(WTA[A-Za-z]+)\.html', md)
        self._log(f"Found tournaments: {keys}")
        return keys

    def update_data(self):
        """Run daily data update: scrape live rankings and save."""
        save_dir = self.data_dir / 'live'
        save_dir.mkdir(exist_ok=True)

        today = datetime.now().strftime('%Y-%m-%d')
        rankings = self.scrape_live_rankings(
            save_path=save_dir / f'wta_live_rankings_{today}.csv')

        if rankings:
            pd.DataFrame(rankings).to_csv(
                save_dir / 'wta_live_rankings_latest.csv', index=False)
            self._log("Daily update complete")
        return rankings

    # ═════════════════════════════════════════════
    # Player DNA — Multi-Axis Profile
    # ═════════════════════════════════════════════

    def player_dna(self, name_or_id, min_year=None, context_min_matches=None):
        """Build a 6-axis statistical DNA profile for a player.

        Axes:
          1. Serve Power    — ace rate percentile among peers
          2. Clutch         — composite of tiebreak%, decisive set%, BP save%
          3. Surface Span   — how balanced surface win rates are (1.0 = equal on all)
          4. Stamina        — win rate in 3-set matches + low retirement rate
          5. Trajectory     — recent form trend (ranking movement over last 2 years)
          6. Dominance      — bagel/breadstick rate + straight-set win %

        Returns dict with raw values, percentiles (0-100 among peers), and context.
        """
        pid = name_or_id if isinstance(name_or_id, (int, float)) else self.get_player_id(name_or_id)
        if pid is None:
            return {'error': 'Player not found'}

        df = self.matches.copy()
        if min_year:
            df = df[df['year'] >= min_year]

        # Auto-scale peer threshold based on time window
        if context_min_matches is None:
            years_span = df['year'].max() - df['year'].min() + 1 if len(df) > 0 else 1
            # ~25 matches/year for a regular tour player
            context_min_matches = max(20, min(100, int(years_span * 15)))

        # --- Compute raw stats for target player ---
        raw = self._compute_dna_raw(pid, df)
        if raw is None:
            return {'error': 'Not enough data for this player'}

        # --- Compute same stats for all peers to get percentiles ---
        # Find peers: players with enough matches in the same time window
        all_pids = set(df['winner_id'].dropna().unique()) | set(df['loser_id'].dropna().unique())
        match_counts = df['winner_id'].value_counts().add(
            df['loser_id'].value_counts(), fill_value=0)
        peers = [p for p in all_pids if match_counts.get(p, 0) >= context_min_matches]

        peer_data = {}
        for p in peers:
            pr = self._compute_dna_raw(p, df)
            if pr is not None:
                peer_data[p] = pr

        if pid not in peer_data:
            peer_data[pid] = raw

        # --- Compute percentiles ---
        axes = ['serve_power', 'clutch', 'surface_span', 'stamina',
                'trajectory', 'dominance']
        percentiles = {}
        for axis in axes:
            vals = sorted([pd[axis] for pd in peer_data.values()])
            n = len(vals)
            if n == 0:
                percentiles[axis] = 50
                continue
            rank = sum(1 for v in vals if v <= raw[axis])
            percentiles[axis] = round(rank / n * 100, 1)

        # --- Find most similar historical player ---
        similar = self._find_similar_players(pid, peer_data, axes, top_n=5)

        return {
            'player_name': self.player_name(pid),
            'player_id': pid,
            'raw': raw,
            'percentiles': percentiles,
            'axes': axes,
            'similar_players': similar,
            'peer_count': len(peer_data),
            'min_year': min_year,
        }

    def _compute_dna_raw(self, pid, df):
        """Compute raw DNA axis values for a single player."""
        w = df[df['winner_id'] == pid]
        l = df[df['loser_id'] == pid]
        total_matches = len(w) + len(l)
        if total_matches < 20:
            return None

        # 1. SERVE POWER — ace rate
        ace_total = w['w_ace'].sum() + l['l_ace'].sum()
        svpt_total = w['w_svpt'].sum() + l['l_svpt'].sum()
        ace_rate = (ace_total / svpt_total * 100) if svpt_total > 0 else 0

        # 2. CLUTCH — composite of tiebreak%, decisive set%, BP save%
        # Tiebreaks
        tb_won, tb_lost = 0, 0
        for _, row in pd.concat([w, l]).iterrows():
            score = str(row.get('score', ''))
            if '7-6' not in score and '6-7' not in score:
                continue
            is_winner = (row['winner_id'] == pid)
            for s in score.split():
                s_clean = re.sub(r'\(.*?\)', '', s).strip()
                if s_clean == '7-6':
                    if is_winner: tb_won += 1
                    else: tb_lost += 1
                elif s_clean == '6-7':
                    if is_winner: tb_lost += 1
                    else: tb_won += 1
        tb_pct = tb_won / (tb_won + tb_lost) if (tb_won + tb_lost) >= 5 else 0.5

        # Decisive sets (3-set matches)
        three_set_w, three_set_l = 0, 0
        for _, row in w.iterrows():
            score = str(row.get('score', ''))
            if len(score.split()) == 3:
                three_set_w += 1
        for _, row in l.iterrows():
            score = str(row.get('score', ''))
            if len(score.split()) == 3:
                three_set_l += 1
        ds_pct = three_set_w / (three_set_w + three_set_l) if (three_set_w + three_set_l) >= 5 else 0.5

        # BP save %
        bp_faced = w['w_bpFaced'].sum() + l['l_bpFaced'].sum()
        bp_saved = w['w_bpSaved'].sum() + l['l_bpSaved'].sum()
        bp_save_pct = (bp_saved / bp_faced) if bp_faced > 0 else 0.5

        clutch = (tb_pct * 0.35 + ds_pct * 0.35 + bp_save_pct * 0.30) * 100

        # 3. SURFACE SPAN — standard deviation of surface win rates (inverted)
        surface_wpcts = []
        for surf in ['Hard', 'Clay', 'Grass']:
            sw = len(w[w['surface'] == surf])
            sl = len(l[l['surface'] == surf])
            if sw + sl >= 10:
                surface_wpcts.append(sw / (sw + sl))
        if len(surface_wpcts) >= 2:
            # Low std = versatile. Map to 0-100 where 100 = most versatile.
            std = np.std(surface_wpcts)
            surface_span = max(0, (1 - std * 4)) * 100  # 0.25 std -> score 0
        else:
            surface_span = 50  # not enough data

        # 4. STAMINA — 3-set win rate + low retirement rate
        three_set_total = three_set_w + three_set_l
        three_set_wpct = three_set_w / three_set_total if three_set_total >= 10 else 0.5

        # Retirement rate (as loser — how often did this player retire)
        ret_count = 0
        for _, row in l.iterrows():
            score = str(row.get('score', ''))
            if re.search(r'RET|Ret|ret', score):
                ret_count += 1
        ret_rate = ret_count / len(l) if len(l) > 0 else 0
        stamina = (three_set_wpct * 0.7 + (1 - ret_rate) * 0.3) * 100

        # 5. TRAJECTORY — ranking improvement over recent period
        # Get ranking at start and end of window
        w_ranks = w[['tourney_date', 'winner_rank']].rename(
            columns={'winner_rank': 'rank'})
        l_ranks = l[['tourney_date', 'loser_rank']].rename(
            columns={'loser_rank': 'rank'})
        all_ranks = pd.concat([w_ranks, l_ranks]).dropna(subset=['rank'])
        all_ranks = all_ranks.sort_values('tourney_date')

        if len(all_ranks) >= 10:
            recent_third = all_ranks.tail(len(all_ranks) // 3)['rank'].median()
            older_third = all_ranks.head(len(all_ranks) // 3)['rank'].median()
            # Improvement = rank going down. Cap at reasonable range.
            improvement = (older_third - recent_third) / max(older_third, 1) * 100
            trajectory = np.clip(improvement, -100, 100)
            # Normalize to 0-100 range (50 = stable, 100 = big improver)
            trajectory = (trajectory + 100) / 2
        else:
            trajectory = 50

        # 6. DOMINANCE — bagel rate + straight-set win %
        bagel_count = 0
        straight_set_w = 0
        for _, row in w.iterrows():
            score = str(row.get('score', ''))
            sets = score.split()
            if len(sets) == 2:
                straight_set_w += 1
            for s in sets:
                s_clean = re.sub(r'\(.*?\)', '', s).strip()
                parts = s_clean.split('-')
                if len(parts) == 2:
                    try:
                        a, b = int(parts[0]), int(parts[1])
                        if a == 6 and b == 0:
                            bagel_count += 1
                    except ValueError:
                        pass

        straight_pct = straight_set_w / len(w) if len(w) > 0 else 0
        bagel_rate = bagel_count / len(w) * 10 if len(w) > 0 else 0  # scale up
        dominance = (straight_pct * 0.6 + min(bagel_rate, 1.0) * 0.4) * 100

        return {
            'serve_power': ace_rate,
            'clutch': clutch,
            'surface_span': surface_span,
            'stamina': stamina,
            'trajectory': trajectory,
            'dominance': dominance,
            'total_matches': total_matches,
            # Extra context
            '_ace_rate': ace_rate,
            '_tb_record': f"{tb_won}W-{tb_lost}L",
            '_ds_record': f"{three_set_w}W-{three_set_l}L",
            '_bp_save_pct': round(bp_save_pct * 100, 1),
            '_surface_wpcts': {s: round(surface_wpcts[i] * 100, 1)
                               for i, s in enumerate(['Hard', 'Clay', 'Grass'][:len(surface_wpcts)])},
            '_straight_set_pct': round(straight_pct * 100, 1),
            '_bagels_dealt': bagel_count,
        }

    def _find_similar_players(self, target_pid, peer_data, axes, top_n=5):
        """Find players with most similar DNA profiles using percentile-space distance.

        Computes percentile ranks for all peers, then finds the closest by
        Euclidean distance in percentile space. This gives more meaningful
        separation than cosine similarity on raw values.
        """
        if target_pid not in peer_data:
            return []

        # Build percentile ranks for each axis
        axis_values = {a: sorted([(pid, d[a]) for pid, d in peer_data.items()],
                                 key=lambda x: x[1])
                       for a in axes}
        n = len(peer_data)
        # pid -> {axis: percentile}
        pctl_map = defaultdict(dict)
        for a in axes:
            for rank_i, (pid, _) in enumerate(axis_values[a]):
                pctl_map[pid][a] = (rank_i + 1) / n * 100

        target_vec = np.array([pctl_map[target_pid][a] for a in axes])

        similarities = []
        for pid in peer_data:
            if pid == target_pid:
                continue
            vec = np.array([pctl_map[pid][a] for a in axes])
            dist = np.linalg.norm(target_vec - vec)
            # Convert distance to similarity (0-100 scale, 100 = identical)
            # Max possible distance = sqrt(6 * 100^2) ≈ 245
            similarity = max(0, 100 - dist / 2.45)
            similarities.append({
                'player_name': self.player_name(pid),
                'player_id': pid,
                'similarity': round(similarity, 1),
                'total_matches': peer_data[pid]['total_matches'],
            })

        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        return similarities[:top_n]

    # ═════════════════════════════════════════════
    # Clutch Index — Pressure Performance
    # ═════════════════════════════════════════════

    def clutch_index(self, min_matches=50, min_year=None, top_n=15):
        """Composite pressure performance ranking.

        Combines tiebreak win%, decisive set win%, BP save%, and comeback rate
        into a single index (0-100). Only includes players with enough data
        in each category.
        """
        df = self.matches.copy()
        if min_year:
            df = df[df['year'] >= min_year]

        # Gather per-player stats
        players = {}

        # Tiebreaks
        for _, row in df.iterrows():
            score = str(row.get('score', ''))
            if '7-6' not in score and '6-7' not in score:
                continue
            wid, lid = row['winner_id'], row['loser_id']
            if pd.isna(wid) or pd.isna(lid):
                continue
            for s in score.split():
                s_clean = re.sub(r'\(.*?\)', '', s).strip()
                if s_clean == '7-6':
                    players.setdefault(wid, {}).setdefault('tb', [0, 0])[0] += 1
                    players.setdefault(lid, {}).setdefault('tb', [0, 0])[1] += 1
                elif s_clean == '6-7':
                    players.setdefault(lid, {}).setdefault('tb', [0, 0])[0] += 1
                    players.setdefault(wid, {}).setdefault('tb', [0, 0])[1] += 1

        # Decisive sets + comebacks + match counts
        for _, row in df.iterrows():
            score = str(row.get('score', ''))
            if not score or score == 'nan':
                continue
            wid, lid = row['winner_id'], row['loser_id']
            if pd.isna(wid) or pd.isna(lid):
                continue

            players.setdefault(wid, {}).setdefault('matches', 0)
            players[wid]['matches'] += 1
            players.setdefault(lid, {}).setdefault('matches', 0)
            players[lid]['matches'] += 1

            sets = score.split()
            if len(sets) == 3:
                players.setdefault(wid, {}).setdefault('ds', [0, 0])[0] += 1
                players.setdefault(lid, {}).setdefault('ds', [0, 0])[1] += 1

            # Comeback: lost first set but won match
            if len(sets) >= 2:
                try:
                    first_set = re.sub(r'\(.*?\)', '', sets[0]).split('-')
                    if len(first_set) == 2 and int(first_set[1]) > int(first_set[0]):
                        players.setdefault(wid, {}).setdefault('comeback', [0, 0])[0] += 1
                    players.setdefault(wid, {}).setdefault('comeback', [0, 0])[1] += 1
                except (ValueError, IndexError):
                    pass

        # BP save rate
        bp_df = df.dropna(subset=['w_bpFaced', 'w_bpSaved'])
        for _, row in bp_df.iterrows():
            wid, lid = row['winner_id'], row['loser_id']
            w_faced, w_saved = row.get('w_bpFaced', 0), row.get('w_bpSaved', 0)
            l_faced, l_saved = row.get('l_bpFaced', 0), row.get('l_bpSaved', 0)
            if w_faced and not pd.isna(w_faced) and w_faced > 0:
                p = players.setdefault(wid, {})
                p['bp_faced'] = p.get('bp_faced', 0) + int(w_faced)
                p['bp_saved'] = p.get('bp_saved', 0) + int(w_saved)
            if l_faced and not pd.isna(l_faced) and l_faced > 0:
                p = players.setdefault(lid, {})
                p['bp_faced'] = p.get('bp_faced', 0) + int(l_faced)
                p['bp_saved'] = p.get('bp_saved', 0) + int(l_saved)

        # Build index
        results = []
        for pid, stats in players.items():
            if stats.get('matches', 0) < min_matches:
                continue

            tb = stats.get('tb', [0, 0])
            tb_total = tb[0] + tb[1]
            tb_pct = tb[0] / tb_total if tb_total >= 10 else None

            ds = stats.get('ds', [0, 0])
            ds_total = ds[0] + ds[1]
            ds_pct = ds[0] / ds_total if ds_total >= 10 else None

            bp_f = stats.get('bp_faced', 0)
            bp_s = stats.get('bp_saved', 0)
            bp_pct = bp_s / bp_f if bp_f >= 20 else None

            cb = stats.get('comeback', [0, 0])
            cb_pct = cb[0] / cb[1] if cb[1] >= 20 else None

            # Need at least 3 of 4 components
            components = [x for x in [tb_pct, ds_pct, bp_pct, cb_pct] if x is not None]
            if len(components) < 3:
                continue

            # Weighted composite (each 0-1, combined to 0-100)
            score = 0
            weight = 0
            if tb_pct is not None:
                score += tb_pct * 30
                weight += 30
            if ds_pct is not None:
                score += ds_pct * 30
                weight += 30
            if bp_pct is not None:
                score += bp_pct * 25
                weight += 25
            if cb_pct is not None:
                score += cb_pct * 15
                weight += 15

            clutch_score = (score / weight) * 100 if weight > 0 else 0

            results.append({
                'player_name': self.player_name(pid),
                'player_id': pid,
                'clutch_index': round(clutch_score, 1),
                'tb_pct': round(tb_pct * 100, 1) if tb_pct else None,
                'ds_pct': round(ds_pct * 100, 1) if ds_pct else None,
                'bp_save_pct': round(bp_pct * 100, 1) if bp_pct else None,
                'comeback_pct': round(cb_pct * 100, 1) if cb_pct else None,
                'matches': stats['matches'],
            })

        return sorted(results, key=lambda x: x['clutch_index'], reverse=True)[:top_n]

    # ═════════════════════════════════════════════
    # Surface Versatility
    # ═════════════════════════════════════════════

    def surface_versatility(self, min_matches_per_surface=20, min_year=None, top_n=15):
        """Rank players by how balanced their surface performance is.

        A "versatile" player wins at ~similar rates on Hard, Clay, and Grass.
        A "specialist" has a big gap between best and worst surface.
        Returns both extremes.
        """
        df = self.matches.copy()
        if min_year:
            df = df[df['year'] >= min_year]

        all_pids = set(df['winner_id'].dropna().unique()) | set(df['loser_id'].dropna().unique())

        results = []
        for pid in all_pids:
            surface_records = {}
            for surf in ['Hard', 'Clay', 'Grass']:
                sdf = df[df['surface'] == surf]
                sw = len(sdf[sdf['winner_id'] == pid])
                sl = len(sdf[sdf['loser_id'] == pid])
                if sw + sl >= min_matches_per_surface:
                    surface_records[surf] = {
                        'wins': sw, 'losses': sl,
                        'win_pct': round(sw / (sw + sl) * 100, 1),
                    }

            if len(surface_records) < 2:
                continue

            wpcts = [v['win_pct'] for v in surface_records.values()]
            gap = max(wpcts) - min(wpcts)
            avg_wpct = np.mean(wpcts)

            # Versatility score: high average + low gap
            # Penalize low average to avoid calling a 45%/45%/45% player "versatile"
            versatility = max(0, avg_wpct - gap)

            best_surf = max(surface_records, key=lambda s: surface_records[s]['win_pct'])
            worst_surf = min(surface_records, key=lambda s: surface_records[s]['win_pct'])

            results.append({
                'player_name': self.player_name(pid),
                'player_id': pid,
                'versatility_score': round(versatility, 1),
                'surface_gap': round(gap, 1),
                'avg_win_pct': round(avg_wpct, 1),
                'surfaces': surface_records,
                'best_surface': best_surf,
                'worst_surface': worst_surf,
            })

        versatile = sorted(results, key=lambda x: x['versatility_score'], reverse=True)[:top_n]
        specialists = sorted(results, key=lambda x: x['surface_gap'], reverse=True)[:top_n]

        return {'versatile': versatile, 'specialists': specialists}

    # ═════════════════════════════════════════════
    # Form Divergence — Hot/Cold Tracker
    # ═════════════════════════════════════════════

    def form_divergence(self, window=20, min_career=50, top_n=15, reference_date=None):
        """Who's over/under-performing their career baseline right now?

        Compares a player's win rate in their last `window` matches
        against their career win rate. Big positive = hot streak relative
        to their own level. Big negative = cold spell.

        Returns both hottest and coldest players.
        """
        ref = pd.Timestamp(reference_date) if reference_date else pd.Timestamp.now()
        df = self.matches[self.matches['tourney_date'] <= ref].copy()

        all_pids = set(df['winner_id'].dropna().unique()) | set(df['loser_id'].dropna().unique())

        results = []
        for pid in all_pids:
            # Build timeline
            w = df[df['winner_id'] == pid][['tourney_date']].copy()
            w['result'] = 1
            l = df[df['loser_id'] == pid][['tourney_date']].copy()
            l['result'] = 0
            timeline = pd.concat([w, l]).sort_values('tourney_date')

            if len(timeline) < min_career:
                continue

            career_wpct = timeline['result'].mean() * 100
            recent = timeline.tail(window)
            recent_wpct = recent['result'].mean() * 100
            divergence = recent_wpct - career_wpct

            # Recent form string (last 10 results)
            form_str = ''.join(['W' if r else 'L' for r in timeline.tail(10)['result']])

            results.append({
                'player_name': self.player_name(pid),
                'player_id': pid,
                'career_win_pct': round(career_wpct, 1),
                'recent_win_pct': round(recent_wpct, 1),
                'divergence': round(divergence, 1),
                'career_matches': len(timeline),
                'form': form_str,
                'last_match': timeline.iloc[-1]['tourney_date'],
            })

        # Filter to active players (played within last 60 days)
        cutoff = ref - pd.Timedelta(days=60)
        results = [r for r in results if r['last_match'] >= cutoff]

        hot = sorted(results, key=lambda x: x['divergence'], reverse=True)[:top_n]
        cold = sorted(results, key=lambda x: x['divergence'])[:top_n]

        return {'hot': hot, 'cold': cold}

    # ═════════════════════════════════════════════
    # Fatigue Intelligence
    # ═════════════════════════════════════════════

    def fatigue_report(self, name_or_id, lookback_years=3):
        """Analyze how a player performs under different match loads.

        Splits matches by games played in prior 14 days into
        "fresh" (<30 games), "normal" (30-60), "heavy" (60+)
        and compares win rates.
        """
        pid = name_or_id if isinstance(name_or_id, (int, float)) else self.get_player_id(name_or_id)
        if pid is None:
            return {'error': 'Player not found'}

        cutoff_year = datetime.now().year - lookback_years
        df = self.matches[self.matches['year'] >= cutoff_year].copy()
        df = df.sort_values('tourney_date')

        # Build timeline with games-in-14d for this player
        w = df[df['winner_id'] == pid][['tourney_date', 'score']].copy()
        w['result'] = 1
        l = df[df['loser_id'] == pid][['tourney_date', 'score']].copy()
        l['result'] = 0
        timeline = pd.concat([w, l]).sort_values('tourney_date').reset_index(drop=True)

        if len(timeline) < 20:
            return {'error': 'Not enough recent matches'}

        # Compute games per match
        def _count_games(score):
            total = 0
            for s in str(score).split():
                s_clean = re.sub(r'\(.*?\)', '', s).strip()
                parts = s_clean.split('-')
                if len(parts) == 2:
                    try:
                        total += int(parts[0]) + int(parts[1])
                    except ValueError:
                        pass
            return total

        timeline['games'] = timeline['score'].apply(_count_games)

        # For each match, compute games in prior 14 days
        dates = timeline['tourney_date'].values
        games = timeline['games'].values
        load_14d = []
        for i in range(len(timeline)):
            cutoff_date = dates[i] - np.timedelta64(14, 'D')
            prior_games = sum(games[j] for j in range(i)
                              if dates[j] >= cutoff_date and dates[j] < dates[i])
            load_14d.append(prior_games)

        timeline['load_14d'] = load_14d

        # Bucket into load categories
        fresh = timeline[timeline['load_14d'] < 30]
        normal = timeline[(timeline['load_14d'] >= 30) & (timeline['load_14d'] < 60)]
        heavy = timeline[timeline['load_14d'] >= 60]

        def _bucket_stats(bucket, label):
            n = len(bucket)
            if n == 0:
                return {'label': label, 'matches': 0, 'win_pct': None, 'avg_load': None}
            return {
                'label': label,
                'matches': n,
                'win_pct': round(bucket['result'].mean() * 100, 1),
                'avg_load': round(bucket['load_14d'].mean(), 1),
            }

        buckets = [
            _bucket_stats(fresh, 'Fresh (<30 games)'),
            _bucket_stats(normal, 'Normal (30-60 games)'),
            _bucket_stats(heavy, 'Heavy (60+ games)'),
        ]

        # Performance drop under load
        fresh_wpct = fresh['result'].mean() if len(fresh) > 0 else None
        heavy_wpct = heavy['result'].mean() if len(heavy) >= 5 else None
        fatigue_drop = None
        if fresh_wpct is not None and heavy_wpct is not None:
            fatigue_drop = round((fresh_wpct - heavy_wpct) * 100, 1)

        return {
            'player_name': self.player_name(pid),
            'player_id': pid,
            'buckets': buckets,
            'fatigue_drop': fatigue_drop,
            'total_matches': len(timeline),
            'lookback_years': lookback_years,
        }

    # ═════════════════════════════════════════════
    # Weekly Report Generator
    # ═════════════════════════════════════════════

    def weekly_report(self, date=None):
        """Generate ranked post ideas for this week."""
        d = date or datetime.now().strftime('%Y-%m-%d')
        ref_year = int(d[:4])
        ideas = []

        # 1. Current #1 streak
        no1 = self.current_no1(reference_date=d)
        if no1:
            ideas.append({
                'priority': 1,
                'type': 'stat_card',
                'template': 'crown_card',
                'headline': f"{no1['player_name']}: {no1['weeks']} consecutive weeks at #1",
                'data': no1,
            })

        # 2. Current tournaments
        tourneys = self.current_tournaments(d)
        for t in tourneys:
            ideas.append({
                'priority': 3,
                'type': 'tournament',
                'template': 'info_card',
                'headline': f"This week: {t['tourney_name']} ({t.get('surface', '?')})",
                'data': t,
            })

        # 3. Round-number anniversaries
        for event in self.on_this_week(d):
            years_ago = ref_year - event['year']
            if years_ago in (5, 10, 15, 20, 25, 30, 40, 50):
                ideas.append({
                    'priority': 2,
                    'type': 'anniversary',
                    'template': 'history_card',
                    'headline': (f"{years_ago} yrs ago: {event['winner']} won "
                                 f"{event['tournament']}"),
                    'data': event,
                })

        # 4. Title milestones this season
        finals_yr = self.matches[
            (self.matches['round'] == 'F') & (self.matches['year'] == ref_year)]
        seen = set()
        for _, f in finals_yr.iterrows():
            wid = int(f['winner_id'])
            if wid in seen:
                continue
            seen.add(wid)
            t = self.player_titles(wid)
            if t['count'] % 5 == 0 and t['count'] >= 10:
                ideas.append({
                    'priority': 1,
                    'type': 'milestone',
                    'template': 'milestone_card',
                    'headline': (f"{f['winner_name']}: {t['count']}th career title "
                                 f"({f['tourney_name']})"),
                    'data': {'count': t['count'], 'tournament': f['tourney_name']},
                })

        # 5. Active win streaks (10+)
        for s in self.win_streaks(min_streak=10):
            if s['is_active']:
                ideas.append({
                    'priority': 2,
                    'type': 'streak',
                    'template': 'stat_card',
                    'headline': f"{s['player_name']}: {s['length']}-match win streak (active)",
                    'data': s,
                })

        ideas.sort(key=lambda x: x['priority'])
        return ideas

    # ═════════════════════════════════════════════
    # Formatted Output
    # ═════════════════════════════════════════════

    def print_no1_leaderboard(self, reference_date=None):
        streaks = self.consecutive_weeks_at_no1(top_n=15, reference_date=reference_date)
        print(f"\n{'ALL-TIME CONSECUTIVE WEEKS AT WTA #1':^60}")
        print(f"{'─' * 60}")
        for i, s in enumerate(streaks, 1):
            active = '  ◀ ACTIVE' if s.get('is_active') else ''
            src = '  [hist]' if s.get('source') == 'historical' else ''
            print(f"  {i:2d}. {s['player_name']:<28s} {s['weeks']:>4d} weeks{active}{src}")
        print()

    def print_report(self, date=None):
        ideas = self.weekly_report(date)
        d = date or datetime.now().strftime('%Y-%m-%d')
        print(f"\n{'═' * 60}")
        print(f" POST IDEAS — {d}")
        print(f"{'═' * 60}")
        priority_icons = {1: '●', 2: '◐', 3: '○'}
        for idea in ideas:
            icon = priority_icons.get(idea['priority'], '○')
            print(f"  {icon} [{idea['type']:12s}] {idea['headline']}")
        if not ideas:
            print("  (No auto-generated ideas — check live scraping)")
        print()


# ═════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='WomensTennisTalk Stats Engine')
    parser.add_argument('--date', default='2026-03-17',
                        help='Reference date (YYYY-MM-DD)')
    parser.add_argument('--no1', action='store_true',
                        help='Consecutive weeks at #1 leaderboard')
    parser.add_argument('--titles', type=str,
                        help='Career titles for player name')
    parser.add_argument('--h2h', nargs=2, metavar='PLAYER',
                        help='Head-to-head: --h2h Sabalenka Rybakina')
    parser.add_argument('--tournament', type=str,
                        help='Tournament history')
    parser.add_argument('--country', type=str,
                        help='Country records (IOC code)')
    parser.add_argument('--streaks', type=str,
                        help='Win streaks for player')
    parser.add_argument('--surface', type=str,
                        help='Surface leaders (Hard/Clay/Grass)')
    parser.add_argument('--report', action='store_true',
                        help='Full weekly post ideas report')
    parser.add_argument('--update', action='store_true',
                        help='Scrape live rankings and save')
    parser.add_argument('--player', type=str,
                        help='Player profile — all interesting stats in one shot')
    parser.add_argument('--bagels', action='store_true',
                        help='Bagel (6-0) and breadstick (6-1) leaderboard')
    parser.add_argument('--upsets', action='store_true',
                        help='Biggest upsets by ranking gap')
    parser.add_argument('--tiebreaks', action='store_true',
                        help='Tiebreak win percentage leaders')
    parser.add_argument('--tourney-streak', type=str, metavar='TOURNAMENT',
                        help='Consecutive match wins at a tournament')
    parser.add_argument('--three-set', action='store_true',
                        help='Deciding set win percentage leaders')
    parser.add_argument('--breakpoints', type=str, choices=['conversion', 'saved'],
                        help='Break point leaders (conversion or saved)')
    parser.add_argument('--year', type=int, default=None,
                        help='Filter stats from this year onward')
    parser.add_argument('--dna', type=str, metavar='PLAYER',
                        help='Player DNA profile (6-axis radar)')
    parser.add_argument('--clutch', action='store_true',
                        help='Clutch Index — pressure performance ranking')
    parser.add_argument('--versatility', action='store_true',
                        help='Surface versatility: most balanced vs specialists')
    parser.add_argument('--form', action='store_true',
                        help='Form divergence: who\'s hot/cold vs their baseline')
    parser.add_argument('--fatigue', type=str, metavar='PLAYER',
                        help='Fatigue intelligence report for a player')
    args = parser.parse_args()

    engine = WTAStatsEngine()

    if args.update:
        engine.update_data()
    elif args.no1:
        engine.print_no1_leaderboard(args.date)
    elif args.titles:
        r = engine.player_titles(args.titles)
        print(f"\n{r['player_name']}: {r['count']} career titles")
        print(f"  By surface: {r['by_surface']}")
        for t in r['titles'][-10:]:
            print(f"  {str(t['date'])[:10]}  {t['tournament']:<30s} "
                  f"def. {t['opponent']}  {t['score']}")
    elif args.player:
        results = engine.find_player(args.player)
        if not results:
            print(f"Player '{args.player}' not found")
            sys.exit(1)
        pid, full_name = results[0]

        print(f"\n{'═' * 60}")
        print(f" PLAYER PROFILE: {full_name.upper()}")
        print(f"{'═' * 60}")

        # Player info
        if not engine.players.empty:
            prow = engine.players[engine.players['player_id'] == pid]
            if not prow.empty:
                p = prow.iloc[0]
                ioc = p.get('ioc', '?')
                hand = {'R': 'Right-handed', 'L': 'Left-handed'}.get(str(p.get('hand', '')), '?')
                ht = p.get('height', '')
                ht_str = f"{int(ht)}cm" if pd.notna(ht) and str(ht) != 'nan' else '?'
                dob = p.get('dob', '')
                age_str = ''
                if pd.notna(dob) and str(dob) != 'nan':
                    try:
                        birth = datetime.strptime(str(int(dob)), '%Y%m%d')
                        age = (datetime.now() - birth).days // 365
                        age_str = f", Age {age}"
                    except (ValueError, TypeError):
                        pass
                print(f"  {ioc} | {hand} | {ht_str}{age_str}")

        # Career titles
        t = engine.player_titles(pid)
        print(f"\n  Career Titles: {t['count']}")
        if t['by_surface']:
            print(f"  By surface: {t['by_surface']}")
        if t['titles']:
            print(f"  Recent titles:")
            for title in t['titles'][-5:]:
                print(f"    {str(title['date'])[:10]}  {title['tournament']}")

        # Win-loss record (recent seasons)
        for yr in [2026, 2025, 2024]:
            yr_matches = engine.matches[engine.matches['year'] == yr]
            w = len(yr_matches[yr_matches['winner_id'] == pid])
            l = len(yr_matches[yr_matches['loser_id'] == pid])
            if w + l > 0:
                pct = w / (w + l) * 100
                print(f"\n  {yr} Record: {w}W-{l}L ({pct:.1f}%)")

        # Win streaks
        streaks = engine.win_streaks(pid)
        if streaks:
            best = streaks[0]
            active = ' (ACTIVE)' if best['is_active'] else ''
            print(f"\n  Best Win Streak: {best['length']} matches "
                  f"({str(best['start'])[:10]} to {str(best['end'])[:10]}){active}")

        # Bagels dealt
        bagels = engine.bagel_tracker(top_n=500)
        for p in bagels['dealt']:
            if p['player_id'] == pid:
                print(f"\n  Bagels Dealt: {p['bagels']} (+ {p['breadsticks']} breadsticks)")
                break
        for p in bagels['received']:
            if p['player_id'] == pid:
                print(f"  Bagels Received: {p['bagels']} (+ {p['breadsticks']} breadsticks)")
                break

        # Tiebreak record
        tb = engine.tiebreak_stats(min_tiebreaks=1, top_n=1000)
        for p in tb:
            if p['player_id'] == pid:
                print(f"\n  Tiebreaks: {p['tb_won']}W-{p['tb_lost']}L ({p['tb_win_pct']}%)")
                break

        # Three-set record
        ts = engine.deciding_set_record(min_matches=1, top_n=1000)
        for p in ts:
            if p['player_id'] == pid:
                print(f"  Three-Set Record: {p['three_set_wins']}W-{p['three_set_losses']}L ({p['win_pct']}%)")
                break

        # Surface breakdown
        print(f"\n  Surface Win Rates:")
        for surf in ['Hard', 'Clay', 'Grass']:
            s_matches = engine.matches[engine.matches['surface'] == surf]
            sw = len(s_matches[s_matches['winner_id'] == pid])
            sl = len(s_matches[s_matches['loser_id'] == pid])
            if sw + sl > 0:
                print(f"    {surf:<6s}: {sw}W-{sl}L ({sw/(sw+sl)*100:.1f}%)")

        # Comeback wins (recent)
        comebacks = engine.comeback_wins(pid, min_year=2020)
        if comebacks['count'] > 0:
            print(f"\n  Comeback Wins (since 2020): {comebacks['count']}")

        # Recent matches (last 10)
        recent_w = engine.matches[engine.matches['winner_id'] == pid][
            ['tourney_date', 'tourney_name', 'round', 'loser_name', 'score']].copy()
        recent_w['result'] = 'W'
        recent_w['opponent'] = recent_w['loser_name']
        recent_l = engine.matches[engine.matches['loser_id'] == pid][
            ['tourney_date', 'tourney_name', 'round', 'winner_name', 'score']].copy()
        recent_l['result'] = 'L'
        recent_l['opponent'] = recent_l['winner_name']
        recent_all = pd.concat([recent_w, recent_l]).sort_values('tourney_date', ascending=False).head(10)
        print(f"\n  Last 10 Matches:")
        for _, m in recent_all.iterrows():
            print(f"    {m['result']} {str(m['tourney_date'])[:10]} {m['tourney_name']:<20s} "
                  f"({m['round']}) vs {m['opponent']}  {m['score']}")

        print()
    elif args.h2h:
        r = engine.h2h(args.h2h[0], args.h2h[1])
        print(f"\n{r['player1']} vs {r['player2']}: {r['p1_wins']}-{r['p2_wins']}")
        for m in r['matches'][-10:]:
            print(f"  {str(m['date'])[:10]}  {m['tournament']} ({m['round']}): "
                  f"{m['winner']}  {m['score']}")
    elif args.bagels:
        r = engine.bagel_tracker(min_year=args.year,
                                 tourney_query=args.tournament)
        label = f" (since {args.year})" if args.year else ""
        label += f" at {args.tournament}" if args.tournament else ""
        print(f"\n{'BAGEL & BREADSTICK LEADERS' + label:^60}")
        print(f"{'─' * 60}")
        print(f"\n  Top bagel dealers:")
        print(f"  {'Player':<28s} {'Bagels':>7s} {'Bread.':>7s} {'Total':>6s}")
        print(f"  {'─' * 50}")
        for p in r['dealt']:
            print(f"  {p['player_name']:<28s} {p['bagels']:>7d} "
                  f"{p['breadsticks']:>7d} {p['total']:>6d}")
        print(f"\n  Most bageled:")
        print(f"  {'Player':<28s} {'Bagels':>7s} {'Bread.':>7s} {'Total':>6s}")
        print(f"  {'─' * 50}")
        for p in r['received']:
            print(f"  {p['player_name']:<28s} {p['bagels']:>7d} "
                  f"{p['breadsticks']:>7d} {p['total']:>6d}")
        print()
    elif args.upsets:
        r = engine.upset_index(min_year=args.year or 2000,
                                tourney_query=args.tournament)
        label = f" at {args.tournament}" if args.tournament else ""
        print(f"\n{'BIGGEST UPSETS' + label:^60}")
        print(f"{'─' * 60}")
        for p in r:
            print(f"  {str(p['date'])[:10]}  {p['tournament']:<20s} "
                  f"({p['round']})")
            print(f"    #{p['winner_rank']} {p['winner']:<22s} d. "
                  f"#{p['loser_rank']} {p['loser']}")
            print(f"    Rank gap: {p['rank_gap']}  |  {p['score']}")
            print()
    elif args.tiebreaks:
        r = engine.tiebreak_stats(min_year=args.year)
        label = f" (since {args.year})" if args.year else ""
        print(f"\n{'TIEBREAK SPECIALISTS' + label:^60}")
        print(f"{'─' * 60}")
        print(f"  {'Player':<28s} {'Won':>4s} {'Lost':>5s} {'Total':>6s} {'Win%':>6s}")
        print(f"  {'─' * 50}")
        for p in r:
            print(f"  {p['player_name']:<28s} {p['tb_won']:>4d} "
                  f"{p['tb_lost']:>5d} {p['tb_total']:>6d} "
                  f"{p['tb_win_pct']:>5.1f}%")
        print()
    elif args.tourney_streak:
        r = engine.tournament_consecutive_wins(args.tourney_streak)
        print(f"\n{'CONSECUTIVE MATCH WINS — ' + args.tourney_streak.upper():^60}")
        print(f"{'─' * 60}")
        for p in r:
            active = '  ◀ ACTIVE' if p['is_active'] else ''
            print(f"  {p['player_name']:<28s} {p['consecutive_wins']:>3d} wins  "
                  f"({p['start_year']}-{p['end_year']}){active}")
        print()
    elif args.three_set:
        r = engine.deciding_set_record(min_year=args.year)
        label = f" (since {args.year})" if args.year else ""
        print(f"\n{'THREE-SET WARRIORS' + label:^60}")
        print(f"{'─' * 60}")
        print(f"  {'Player':<28s} {'Won':>4s} {'Lost':>5s} {'Total':>6s} {'Win%':>6s}")
        print(f"  {'─' * 50}")
        for p in r:
            print(f"  {p['player_name']:<28s} {p['three_set_wins']:>4d} "
                  f"{p['three_set_losses']:>5d} {p['three_set_total']:>6d} "
                  f"{p['win_pct']:>5.1f}%")
        print()
    elif args.breakpoints:
        r = engine.break_point_leaders(min_year=args.year, stat=args.breakpoints)
        label = f" (since {args.year})" if args.year else ""
        if args.breakpoints == 'conversion':
            print(f"\n{'BP CONVERSION LEADERS' + label:^60}")
            print(f"{'─' * 60}")
            print(f"  {'Player':<28s} {'Conv.':>6s} {'Chances':>8s} {'Rate':>6s}")
            print(f"  {'─' * 50}")
            for p in r:
                print(f"  {p['player_name']:<28s} {p['bp_converted']:>6d} "
                      f"{p['bp_chances']:>8d} {p['conversion_pct']:>5.1f}%")
        else:
            print(f"\n{'BP SAVE LEADERS' + label:^60}")
            print(f"{'─' * 60}")
            print(f"  {'Player':<28s} {'Saved':>6s} {'Faced':>7s} {'Rate':>6s}")
            print(f"  {'─' * 50}")
            for p in r:
                print(f"  {p['player_name']:<28s} {p['bp_saved']:>6d} "
                      f"{p['bp_faced']:>7d} {p['save_pct']:>5.1f}%")
        print()
    elif args.tournament:
        r = engine.tournament_history(args.tournament)
        print(f"\n{r['tournament']} — {r['total_editions']} editions")
        print(f"  Most titles: {r['most_titles']}")
        print(f"  Recent finals:")
        for f in r['recent_finals']:
            print(f"    {str(f['tourney_date'])[:10]}  "
                  f"{f['winner_name']} def. {f['loser_name']}  {f['score']}")
    elif args.country:
        r = engine.country_records(args.country)
        print(f"\n{r['country']} — Highest ranked:")
        for name, rank in list(r['highest_ranked'].items())[:10]:
            print(f"  #{int(rank):>3d}  {name}")
        print(f"  Most titles:")
        for name, count in list(r['most_titles'].items())[:5]:
            print(f"  {int(count):>3d}  {name}")
    elif args.streaks:
        r = engine.win_streaks(args.streaks)
        print(f"\nWin streaks for {args.streaks}:")
        for s in r[:5]:
            active = ' (ACTIVE)' if s['is_active'] else ''
            print(f"  {s['length']} wins: {str(s['start'])[:10]} "
                  f"to {str(s['end'])[:10]}{active}")
    elif args.surface:
        r = engine.surface_leaders(args.surface)
        print(f"\n{args.surface} court leaders (min 50 matches):")
        for p in r[:10]:
            print(f"  {p['win_pct']:>5.1f}%  {p['player_name']:<28s} "
                  f"({p['wins']}/{p['total']})")
    elif args.dna:
        r = engine.player_dna(args.dna, min_year=args.year)
        if 'error' in r:
            print(f"Error: {r['error']}")
        else:
            print(f"\n{'═' * 60}")
            print(f" PLAYER DNA: {r['player_name'].upper()}")
            era = f" (since {r['min_year']})" if r['min_year'] else " (all-time)"
            print(f" vs {r['peer_count']} peers{era}")
            print(f"{'═' * 60}")
            print(f"\n  {'Axis':<20s} {'Percentile':>11s}  Context")
            print(f"  {'─' * 56}")
            axis_labels = {
                'serve_power': 'Serve Power',
                'clutch': 'Clutch',
                'surface_span': 'Surface Span',
                'stamina': 'Stamina',
                'trajectory': 'Trajectory',
                'dominance': 'Dominance',
            }
            axis_context = {
                'serve_power': f"ace rate {r['raw']['_ace_rate']:.1f}%",
                'clutch': f"TB {r['raw']['_tb_record']}, BP save {r['raw']['_bp_save_pct']}%",
                'surface_span': ', '.join(f"{s} {p}%" for s, p in r['raw']['_surface_wpcts'].items()),
                'stamina': f"3-set {r['raw']['_ds_record']}",
                'trajectory': 'rank trend',
                'dominance': f"straight sets {r['raw']['_straight_set_pct']}%, {r['raw']['_bagels_dealt']} bagels",
            }
            for axis in r['axes']:
                pctl = r['percentiles'][axis]
                bar = '█' * int(pctl / 5) + '░' * (20 - int(pctl / 5))
                ctx = axis_context.get(axis, '')
                print(f"  {axis_labels[axis]:<20s} {pctl:>5.1f}th  {bar}  {ctx}")

            if r['similar_players']:
                print(f"\n  Plays most like:")
                for sp in r['similar_players'][:3]:
                    print(f"    {sp['similarity']:>5.1f}% match — {sp['player_name']} "
                          f"({sp['total_matches']} matches)")
            print()
    elif args.clutch:
        r = engine.clutch_index(min_year=args.year)
        label = f" (since {args.year})" if args.year else ""
        print(f"\n{'CLUTCH INDEX' + label:^60}")
        print(f"{'─' * 60}")
        print(f"  {'Player':<24s} {'Index':>6s} {'TB%':>6s} {'3set%':>6s} "
              f"{'BPsv%':>6s} {'CB%':>5s}")
        print(f"  {'─' * 55}")
        for p in r:
            tb = f"{p['tb_pct']:>5.1f}" if p['tb_pct'] else '   - '
            ds = f"{p['ds_pct']:>5.1f}" if p['ds_pct'] else '   - '
            bp = f"{p['bp_save_pct']:>5.1f}" if p['bp_save_pct'] else '   - '
            cb = f"{p['comeback_pct']:>4.1f}" if p['comeback_pct'] else '  - '
            print(f"  {p['player_name']:<24s} {p['clutch_index']:>5.1f} "
                  f"{tb}% {ds}% {bp}% {cb}%")
        print()
    elif args.versatility:
        r = engine.surface_versatility(min_year=args.year)
        label = f" (since {args.year})" if args.year else ""
        print(f"\n{'MOST VERSATILE' + label:^60}")
        print(f"{'─' * 60}")
        print(f"  {'Player':<24s} {'Score':>6s} {'Gap':>5s}  {'Hard':>6s} {'Clay':>6s} {'Grass':>6s}")
        print(f"  {'─' * 55}")
        for p in r['versatile'][:10]:
            surfs = p['surfaces']
            h = f"{surfs['Hard']['win_pct']:>5.1f}" if 'Hard' in surfs else '    -'
            c = f"{surfs['Clay']['win_pct']:>5.1f}" if 'Clay' in surfs else '    -'
            g = f"{surfs['Grass']['win_pct']:>5.1f}" if 'Grass' in surfs else '    -'
            print(f"  {p['player_name']:<24s} {p['versatility_score']:>5.1f} "
                  f"{p['surface_gap']:>4.1f}  {h}% {c}% {g}%")
        print(f"\n{'BIGGEST SPECIALISTS' + label:^60}")
        print(f"{'─' * 60}")
        print(f"  {'Player':<24s} {'Gap':>5s}  {'Best':>12s} {'Worst':>12s}")
        print(f"  {'─' * 55}")
        for p in r['specialists'][:10]:
            surfs = p['surfaces']
            best = p['best_surface']
            worst = p['worst_surface']
            print(f"  {p['player_name']:<24s} {p['surface_gap']:>4.1f}  "
                  f"{best} {surfs[best]['win_pct']:>5.1f}%  "
                  f"{worst} {surfs[worst]['win_pct']:>5.1f}%")
        print()
    elif args.form:
        ref_date = args.date
        r = engine.form_divergence(reference_date=ref_date)
        print(f"\n{'HOTTEST FORM (vs career baseline)':^60}")
        print(f"{'─' * 60}")
        print(f"  {'Player':<24s} {'Recent':>7s} {'Career':>7s} {'Diff':>7s}  Form")
        print(f"  {'─' * 55}")
        for p in r['hot'][:10]:
            print(f"  {p['player_name']:<24s} {p['recent_win_pct']:>5.1f}% "
                  f"{p['career_win_pct']:>5.1f}% {p['divergence']:>+6.1f}  {p['form']}")
        print(f"\n{'COLDEST FORM (vs career baseline)':^60}")
        print(f"{'─' * 60}")
        print(f"  {'Player':<24s} {'Recent':>7s} {'Career':>7s} {'Diff':>7s}  Form")
        print(f"  {'─' * 55}")
        for p in r['cold'][:10]:
            print(f"  {p['player_name']:<24s} {p['recent_win_pct']:>5.1f}% "
                  f"{p['career_win_pct']:>5.1f}% {p['divergence']:>+6.1f}  {p['form']}")
        print()
    elif args.fatigue:
        r = engine.fatigue_report(args.fatigue)
        if 'error' in r:
            print(f"Error: {r['error']}")
        else:
            print(f"\n{'═' * 60}")
            print(f" FATIGUE REPORT: {r['player_name'].upper()}")
            print(f" Last {r['lookback_years']} years ({r['total_matches']} matches)")
            print(f"{'═' * 60}")
            print(f"\n  {'Load Bucket':<24s} {'Matches':>8s} {'Win%':>7s} {'Avg Load':>9s}")
            print(f"  {'─' * 50}")
            for b in r['buckets']:
                wpct = f"{b['win_pct']:>5.1f}%" if b['win_pct'] is not None else '    N/A'
                load = f"{b['avg_load']:>7.1f}" if b['avg_load'] is not None else '    N/A'
                print(f"  {b['label']:<24s} {b['matches']:>8d} {wpct} {load}")
            if r['fatigue_drop'] is not None:
                direction = 'drops' if r['fatigue_drop'] > 0 else 'rises'
                print(f"\n  Fatigue effect: win rate {direction} by "
                      f"{abs(r['fatigue_drop']):.1f}pp under heavy load")
            else:
                print(f"\n  Not enough heavy-load matches to measure fatigue effect")
            print()
    else:
        engine.print_no1_leaderboard(args.date)
        engine.print_report(args.date)
