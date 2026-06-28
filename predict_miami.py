"""Miami Open 2026 — Match Predictions.

Trains CatBoost on all historical data, then predicts outcomes for
Miami 2026 matchups using each player's current form/ELO/serve stats.

Usage:
    python predict_miami.py                      # Full draw simulation
    python predict_miami.py --matchup "Sabalenka" "Gauff"   # Single matchup
    python predict_miami.py --card               # Generate prediction card
    python predict_miami.py --json out.json      # Export predictions as JSON
    python predict_miami.py --live --json out.json  # Live: actual results + fresh predictions
"""

import sys
sys.path.insert(0, "src")

import json
import pandas as pd
import numpy as np
from datetime import datetime
from collections import defaultdict, deque
from catboost import CatBoostClassifier

from data_loader import load_matches, load_players
from features import (
    compute_elo, compute_rolling_win_pct, compute_head_to_head,
    compute_rolling_serve_stats, compute_momentum, build_feature_matrix,
    SURFACE_MAP, ROUND_MAP, TOURNEY_LEVEL_MAP, SERVE_FILL, SERVE_WINDOW,
    _expected_score, _safe_div,
)
from advanced_features import compute_advanced_features
from ibm_features import compute_ibm_features
from model import FEATURE_COLS, train_model


# ═══════════════════════════════════════════════════════════════
# Player state tracker — captures per-player stats after pipeline
# ═══════════════════════════════════════════════════════════════

class PlayerStateTracker:
    """Extracts per-player state from the enriched match data.

    After the feature pipeline runs, this class rebuilds the final state
    of every player (ELO, serve stats, momentum, etc.) so we can construct
    feature vectors for hypothetical future matchups.
    """

    def __init__(self, matches, players_df):
        self.players_df = players_df
        self._build_states(matches)

    def _build_states(self, matches):
        """Single pass through enriched matches to capture final player states."""
        self.elo = {}
        self.surface_elo = defaultdict(dict)
        self.serve_stats = defaultdict(lambda: deque(maxlen=SERVE_WINDOW))
        self.last_match_date = {}
        self.win_streak = defaultdict(int)
        self.match_dates = defaultdict(list)
        self.h2h = defaultdict(lambda: defaultdict(int))
        self.win_history = defaultdict(list)
        self.venue_wins = defaultdict(lambda: defaultdict(int))
        self.venue_total = defaultdict(lambda: defaultdict(int))
        self.player_info = {}  # pid -> {name, ioc, hand, ht, dob}
        self.name_to_id = {}

        # Build player info lookup
        if not self.players_df.empty:
            for _, r in self.players_df.iterrows():
                pid = int(r['player_id'])
                first = str(r.get('name_first', '')).strip()
                last = str(r.get('name_last', '')).strip()
                if first and last and first != 'nan':
                    full = f"{first} {last}"
                    self.player_info[pid] = {
                        'name': full,
                        'ioc': r.get('ioc', ''),
                        'hand': r.get('hand', ''),
                        'ht': r.get('height', np.nan),
                        'dob': r.get('dob'),
                    }
                    self.name_to_id[full.lower()] = pid

        # Process matches chronologically
        for _, row in matches.iterrows():
            if pd.isna(row['winner_id']) or pd.isna(row['loser_id']):
                continue
            wid = int(row['winner_id'])
            lid = int(row['loser_id'])
            surf = row.get('surface', 'Hard')
            if pd.isna(surf):
                surf = 'Hard'
            date = row['tourney_date']
            tname = str(row.get('tourney_name', ''))

            # Name -> ID from match data
            wname = str(row.get('winner_name', ''))
            lname = str(row.get('loser_name', ''))
            if wname:
                self.name_to_id[wname.lower()] = wid
            if lname:
                self.name_to_id[lname.lower()] = lid

            # ELO (use pre-computed values from the pipeline)
            if 'winner_elo' in row.index:
                # After update: winner_elo is pre-match, so post-match is higher
                exp_w = _expected_score(row['winner_elo'], row['loser_elo'])
                self.elo[wid] = row['winner_elo'] + 32 * (1 - exp_w)
                self.elo[lid] = row['loser_elo'] + 32 * (0 - (1 - exp_w))
            if 'winner_surface_elo' in row.index:
                exp_ws = _expected_score(row['winner_surface_elo'], row['loser_surface_elo'])
                self.surface_elo[surf][wid] = row['winner_surface_elo'] + 32 * (1 - exp_ws)
                self.surface_elo[surf][lid] = row['loser_surface_elo'] + 32 * (0 - (1 - exp_ws))

            # Serve stats
            for prefix, pid in [('w_', wid), ('l_', lid)]:
                ace = row.get(f'{prefix}ace', np.nan)
                df_ = row.get(f'{prefix}df', np.nan)
                svpt = row.get(f'{prefix}svpt', np.nan)
                first_in = row.get(f'{prefix}1stIn', np.nan)
                first_won = row.get(f'{prefix}1stWon', np.nan)
                second_won = row.get(f'{prefix}2ndWon', np.nan)
                bp_saved = row.get(f'{prefix}bpSaved', np.nan)
                bp_faced = row.get(f'{prefix}bpFaced', np.nan)
                stats = {
                    'ace_rate': _safe_div(ace, svpt, np.nan),
                    'df_rate': _safe_div(df_, svpt, np.nan),
                    'first_serve_pct': _safe_div(first_in, svpt, np.nan),
                    'first_srv_win_pct': _safe_div(first_won, first_in, np.nan),
                    'second_srv_win_pct': _safe_div(second_won,
                        svpt - first_in if (not pd.isna(svpt) and not pd.isna(first_in)) else np.nan, np.nan),
                    'bp_saved_pct': _safe_div(bp_saved, bp_faced, np.nan),
                }
                self.serve_stats[pid].append(stats)

            # Momentum
            self.last_match_date[wid] = date
            self.last_match_date[lid] = date
            self.win_streak[wid] += 1
            self.win_streak[lid] = 0
            self.match_dates[wid].append(date)
            self.match_dates[lid].append(date)

            # H2H
            self.h2h[wid][lid] += 1

            # Win history (for rolling win pct)
            self.win_history[wid].append(1)
            self.win_history[lid].append(0)

            # Venue
            self.venue_wins[wid][tname] += 1
            self.venue_total[wid][tname] += 1
            self.venue_total[lid][tname] += 1

            # Rankings from latest match
            for side, pid in [('winner', wid), ('loser', lid)]:
                rank = row.get(f'{side}_rank')
                pts = row.get(f'{side}_rank_points')
                age = row.get(f'{side}_age')
                if pid not in self.player_info:
                    self.player_info[pid] = {'name': row.get(f'{side}_name', ''), 'ioc': row.get(f'{side}_ioc', '')}
                if not pd.isna(rank):
                    self.player_info[pid]['rank'] = int(rank)
                if not pd.isna(pts):
                    self.player_info[pid]['rank_points'] = int(pts)
                if not pd.isna(age):
                    self.player_info[pid]['age'] = float(age)

    def find_player(self, query):
        """Find player ID by name (fuzzy match)."""
        q = query.lower().strip()
        # Exact match
        if q in self.name_to_id:
            return self.name_to_id[q]
        # Partial match
        for name, pid in self.name_to_id.items():
            if q in name:
                return pid
        return None

    def get_serve_avg(self, pid, stat):
        """Get rolling serve stat average for a player."""
        hist = self.serve_stats[pid]
        vals = [d[stat] for d in hist if not pd.isna(d.get(stat, np.nan))]
        return np.mean(vals) if vals else SERVE_FILL.get(stat, 0.5)

    def get_rolling_win_pct(self, pid, window=10):
        """Get rolling win percentage."""
        hist = self.win_history[pid]
        if not hist:
            return 0.5
        recent = hist[-window:]
        return np.mean(recent)

    def build_feature_row(self, p1_id, p2_id, surface='Hard', round_code='R32',
                          tourney_level='PM', tourney_name='Miami',
                          reference_date=None):
        """Build a single feature row for a hypothetical matchup."""
        ref_date = pd.Timestamp(reference_date) if reference_date else pd.Timestamp.now()

        info1 = self.player_info.get(p1_id, {})
        info2 = self.player_info.get(p2_id, {})

        # ELO
        p1_elo = self.elo.get(p1_id, 1500)
        p2_elo = self.elo.get(p2_id, 1500)
        p1_selo = self.surface_elo.get(surface, {}).get(p1_id, 1500)
        p2_selo = self.surface_elo.get(surface, {}).get(p2_id, 1500)

        # Serve stats
        serve_feats = {}
        for stat in ['ace_rate', 'df_rate', 'first_serve_pct',
                     'first_srv_win_pct', 'second_srv_win_pct', 'bp_saved_pct']:
            p1_val = self.get_serve_avg(p1_id, stat)
            p2_val = self.get_serve_avg(p2_id, stat)
            serve_feats[f'p1_{stat}'] = p1_val
            serve_feats[f'p2_{stat}'] = p2_val
            serve_feats[f'{stat}_diff'] = p1_val - p2_val

        # Momentum
        p1_days = (ref_date - self.last_match_date.get(p1_id, ref_date - pd.Timedelta(days=14))).days
        p2_days = (ref_date - self.last_match_date.get(p2_id, ref_date - pd.Timedelta(days=14))).days

        # Matches last 30 days
        cutoff = ref_date - pd.Timedelta(days=30)
        p1_last30 = sum(1 for d in self.match_dates.get(p1_id, []) if d >= cutoff)
        p2_last30 = sum(1 for d in self.match_dates.get(p2_id, []) if d >= cutoff)

        # H2H
        p1_h2h = self.h2h[p1_id][p2_id]
        p2_h2h = self.h2h[p2_id][p1_id]

        # Rankings
        p1_rank = info1.get('rank', 500)
        p2_rank = info2.get('rank', 500)
        p1_pts = info1.get('rank_points', 0)
        p2_pts = info2.get('rank_points', 0)

        # Age / height
        p1_age = info1.get('age', 25)
        p2_age = info2.get('age', 25)
        p1_ht = info1.get('ht', 170)
        p2_ht = info2.get('ht', 170)
        if pd.isna(p1_ht):
            p1_ht = 170
        if pd.isna(p2_ht):
            p2_ht = 170

        # Venue win pct
        p1_venue_total = self.venue_total[p1_id].get(tourney_name, 0)
        p2_venue_total = self.venue_total[p2_id].get(tourney_name, 0)
        p1_venue_pct = self.venue_wins[p1_id].get(tourney_name, 0) / max(p1_venue_total, 1)
        p2_venue_pct = self.venue_wins[p2_id].get(tourney_name, 0) / max(p2_venue_total, 1)

        # ELO probability
        elo_prob = _expected_score(p1_elo, p2_elo)

        # Seed diff (use rank as proxy)
        seed1 = min(p1_rank, 33) if p1_rank <= 32 else 0
        seed2 = min(p2_rank, 33) if p2_rank <= 32 else 0

        row = {
            'elo_diff': p1_elo - p2_elo,
            'surface_elo_diff': p1_selo - p2_selo,
            'p1_elo': p1_elo,
            'p2_elo': p2_elo,
            'p1_surface_elo': p1_selo,
            'p2_surface_elo': p2_selo,
            'win_pct_diff_10': self.get_rolling_win_pct(p1_id, 10) - self.get_rolling_win_pct(p2_id, 10),
            'win_pct_diff_25': self.get_rolling_win_pct(p1_id, 25) - self.get_rolling_win_pct(p2_id, 25),
            'win_pct_diff_50': self.get_rolling_win_pct(p1_id, 50) - self.get_rolling_win_pct(p2_id, 50),
            'h2h_diff': p1_h2h - p2_h2h,
            'rank_diff': p2_rank - p1_rank,  # negative = p1 ranked better
            'rank_pts_diff': p1_pts - p2_pts,
            'age_diff': p1_age - p2_age,
            'height_diff': p1_ht - p2_ht,
            'surface': SURFACE_MAP.get(surface, 0),
            'round': ROUND_MAP.get(round_code, 3),
            'tourney_level': TOURNEY_LEVEL_MAP.get(tourney_level, 3),
            'p1_days_rest': float(p1_days),
            'p2_days_rest': float(p2_days),
            'days_rest_diff': float(p1_days - p2_days),
            'p1_win_streak': float(self.win_streak.get(p1_id, 0)),
            'p2_win_streak': float(self.win_streak.get(p2_id, 0)),
            'win_streak_diff': float(self.win_streak.get(p1_id, 0) - self.win_streak.get(p2_id, 0)),
            'p1_matches_last30': float(p1_last30),
            'p2_matches_last30': float(p2_last30),
            'matches_last30_diff': float(p1_last30 - p2_last30),
            # Advanced features — use 0 for diffs we can't compute exactly
            'dominance_score_diff': 0.0,
            'decisive_set_win_pct_diff': 0.0,
            'tiebreak_win_pct_diff': 0.0,
            'comeback_rate_diff': 0.0,
            'retirement_rate_diff': 0.0,
            'elo_slope_diff': 0.0,
            'rank_momentum_diff': 0.0,
            'games_last7d_diff': 0.0,
            'games_last14d_diff': 0.0,
            'three_set_pct_last10_diff': 0.0,
            'venue_win_pct_diff': p1_venue_pct - p2_venue_pct,
            'elo_prob_diff': elo_prob - (1 - elo_prob),
            'surface_h2h_diff': 0.0,
            'is_indoor': 0,
            'tourney_dominance_diff': 0.0,
            'tourney_opp_quality_diff': 0.0,
            'seed_diff': float(seed2 - seed1) if seed1 and seed2 else 0.0,
        }
        row.update(serve_feats)
        return row


# ═══════════════════════════════════════════════════════════════
# Miami Open 2026 — Official WTA Main Draw (released 17 Mar 2026)
# Source: MDS.pdf from miamiopen.com
# 128 draw, Hard (Laykold), $9,415,725
# ═══════════════════════════════════════════════════════════════

NUM_SEEDS = 34  # highest seed number in draw

# Draw positions 1-128 exactly as printed in the official draw PDF.
# Format: (draw_pos, seed_or_0, player_name)
# seed=0 means unseeded
MIAMI_DRAW = [
    # ── TOP HALF (positions 1-64) ──
    (1,   1, "Aryna Sabalenka"),
    (2,   0, "BYE"),
    (3,   0, "Ann Li"),
    (4,   0, "Kimberly Birrell"),
    (5,   0, "Caty McNally"),
    (6,   0, "Rebeka Masarova"),
    (7,   0, "BYE"),
    (8,  29, "Xinyu Wang"),
    (9,  23, "Qinwen Zheng"),
    (10,  0, "BYE"),
    (11,  0, "Jennifer Brady"),
    (12,  0, "Sloane Stephens"),
    (13,  0, "Elena-Gabriela Ruse"),
    (14,  0, "Antonia Ruzic"),
    (15,  0, "BYE"),
    (16, 15, "Madison Keys"),
    (17,  9, "Elina Svitolina"),
    (18,  0, "BYE"),
    (19,  0, "Emerson Jones"),
    (20,  0, "Linda Fruhvirtova"),
    (21,  0, "Hailey Baptiste"),
    (22,  0, "Tatjana Maria"),
    (23,  0, "BYE"),
    (24, 19, "Liudmila Samsonova"),
    (25, 25, "Jelena Ostapenko"),
    (26,  0, "BYE"),
    (27,  0, "Dayana Yastremska"),
    (28,  0, "Ashlyn Krueger"),
    (29,  0, "Lulu Sun"),
    (30,  0, "Taylor Townsend"),
    (31,  0, "BYE"),
    (32,  7, "Jasmine Paolini"),
    (33,  3, "Elena Rybakina"),
    (34,  0, "BYE"),
    (35,  0, "Janice Tjen"),
    (36,  0, "Yulia Putintseva"),
    (37,  0, "Solana Sierra"),
    (38,  0, "Kamilla Rakhimova"),
    (39,  0, "BYE"),
    (40, 27, "Marta Kostyuk"),
    (41, 18, "Iva Jovic"),
    (42,  0, "BYE"),
    (43,  0, "Paula Badosa"),
    (44,  0, "Aliaksandra Sasnovich"),
    (45,  0, "Sara Bejlek"),
    (46,  0, "Talia Gibson"),
    (47,  0, "BYE"),
    (48, 16, "Naomi Osaka"),
    (49, 11, "Ekaterina Alexandrova"),
    (50,  0, "BYE"),
    (51,  0, "Lilli Tagger"),
    (52,  0, "Ella Seidel"),
    (53,  0, "Viktorija Golubic"),
    (54,  0, "Peyton Stearns"),
    (55,  0, "BYE"),
    (56, 34, "Jaqueline Cristian"),
    (57, 26, "Leylah Fernandez"),
    (58,  0, "BYE"),
    (59,  0, "Emiliana Arango"),
    (60,  0, "Oksana Selekhmeteva"),
    (61,  0, "Francesca Jones"),
    (62,  0, "Venus Williams"),
    (63,  0, "BYE"),
    (64,  5, "Jessica Pegula"),
    # ── BOTTOM HALF (positions 65-128) ──
    (65,  6, "Amanda Anisimova"),
    (66,  0, "BYE"),
    (67,  0, "Simona Waltert"),
    (68,  0, "Ajla Tomljanovic"),
    (69,  0, "Eva Lys"),
    (70,  0, "Yuliia Starodubtseva"),
    (71,  0, "BYE"),
    (72, 30, "Cristina Bucsa"),
    (73, 20, "Diana Shnaider"),
    (74,  0, "BYE"),
    (75,  0, "Tereza Valentova"),
    (76,  0, "Katie Volynets"),
    (77,  0, "Zeynep Sonmez"),
    (78,  0, "Beatriz Haddad Maia"),
    (79,  0, "BYE"),
    (80, 12, "Belinda Bencic"),
    (81, 14, "Linda Noskova"),
    (82,  0, "BYE"),
    (83,  0, "Shuai Zhang"),
    (84,  0, "Sorana Cirstea"),
    (85,  0, "Dalma Galfi"),
    (86,  0, "Elvina Kalieva"),
    (87,  0, "BYE"),
    (88, 21, "Elise Mertens"),
    (89, 33, "Maria Sakkari"),
    (90,  0, "BYE"),
    (91,  0, "Alycia Parks"),
    (92,  0, "Sinja Kraus"),
    (93,  0, "Darja Semenistaja"),
    (94,  0, "Elisabetta Cocciaretto"),
    (95,  0, "BYE"),
    (96,  4, "Coco Gauff"),
    (97,  8, "Mirra Andreeva"),
    (98,  0, "BYE"),
    (99,  0, "McCartney Kessler"),
    (100, 0, "Magdalena Frech"),
    (101, 0, "Darja Vidmanova"),
    (102, 0, "Elsa Jacquemot"),
    (103, 0, "BYE"),
    (104,32, "Marie Bouzkova"),
    (105,22, "Anna Kalinskaya"),
    (106, 0, "BYE"),
    (107, 0, "Anastasia Zakharova"),
    (108, 0, "Anna Bondar"),
    (109, 0, "Sofia Kenin"),
    (110, 0, "Anna Blinkova"),
    (111, 0, "BYE"),
    (112,10, "Victoria Mboko"),
    (113,13, "Karolina Muchova"),
    (114, 0, "BYE"),
    (115, 0, "Katerina Siniakova"),
    (116, 0, "Camila Osorio"),
    (117, 0, "Katie Boulter"),
    (118, 0, "Jessica Bouzas Maneiro"),
    (119, 0, "BYE"),
    (120,17, "Clara Tauson"),
    (121,31, "Alexandra Eala"),
    (122, 0, "BYE"),
    (123, 0, "Laura Siegemund"),
    (124, 0, "Petra Marcinko"),
    (125, 0, "Magda Linette"),
    (126, 0, "Varvara Gracheva"),
    (127, 0, "BYE"),
    (128, 2, "Iga Swiatek"),
]


def build_draw_from_official(tracker):
    """Convert the official MIAMI_DRAW into bracket-order tuples.

    Returns list of (seed_or_0, name, player_id) in bracket order (1-128).
    BYEs get player_id=None. Players not found get pid=-1 (sentinel)
    so they don't get treated as BYEs in simulation.
    """
    draw = []
    for pos, seed, name in MIAMI_DRAW:
        if name == "BYE":
            draw.append((0, "BYE", None))
        else:
            pid = tracker.find_player(name)
            # Use -1 sentinel for not-found players so they aren't treated as BYEs
            draw.append((seed, name, pid if pid else -1))
    return draw


def simulate_tournament(tracker, model, draw=None, seeds=None, surface='Hard',
                        tourney_level='PM', tourney_name='Miami',
                        reference_date='2026-03-19'):
    """Simulate a full 128-player tournament bracket.

    If `draw` is provided, uses the full 128-player bracket.
    Falls back to `seeds` (legacy 16-seed mode) if draw is None.
    Returns round-by-round results.
    """
    if draw is not None:
        current_round = [(s, name, pid) for s, name, pid in draw]
        round_names = [
            ('R128', 'ROUND OF 128'), ('R64', 'ROUND OF 64'),
            ('R32', 'ROUND OF 32'), ('R16', 'ROUND OF 16'),
            ('QF', 'QUARTERFINALS'), ('SF', 'SEMIFINALS'), ('F', 'FINAL'),
        ]
    elif seeds is not None:
        current_round = [(s, name, tracker.find_player(name))
                         for s, name in seeds[:16]]
        round_names = [('R16', 'ROUND OF 16'), ('QF', 'QUARTERFINALS'),
                       ('SF', 'SEMIFINALS'), ('F', 'FINAL')]
    else:
        raise ValueError("Must provide draw or seeds")

    results = []
    for round_code, round_name in round_names:
        round_results = []
        next_round = []

        for i in range(0, len(current_round), 2):
            if i + 1 >= len(current_round):
                next_round.append(current_round[i])
                continue

            s1, name1, pid1 = current_round[i]
            s2, name2, pid2 = current_round[i + 1]

            # Handle BYEs (pid=None means BYE)
            if pid1 is None:
                next_round.append(current_round[i + 1])
                continue
            if pid2 is None:
                next_round.append(current_round[i])
                continue

            # Resolve player IDs (pid=-1 means not found in database)
            p1_id = pid1 if pid1 and pid1 > 0 else tracker.find_player(name1)
            p2_id = pid2 if pid2 and pid2 > 0 else tracker.find_player(name2)

            if not p1_id or not p2_id:
                winner = current_round[i] if s1 < s2 else current_round[i + 1]
                next_round.append(winner)
                round_results.append({
                    'p1_seed': s1, 'p1_name': name1,
                    'p2_seed': s2, 'p2_name': name2,
                    'p1_prob': 0.5, 'winner': winner[1],
                    'winner_seed': winner[0],
                    'note': 'player not found',
                })
                continue

            row = tracker.build_feature_row(
                p1_id, p2_id, surface=surface, round_code=round_code,
                tourney_level=tourney_level, tourney_name=tourney_name,
                reference_date=reference_date)

            feature_row = pd.DataFrame([row])[FEATURE_COLS]
            prob = model.predict_proba(feature_row)[0][1]  # P(p1 wins)

            winner = current_round[i] if prob >= 0.5 else current_round[i + 1]
            next_round.append(winner)

            round_results.append({
                'p1_seed': s1, 'p1_name': name1,
                'p2_seed': s2, 'p2_name': name2,
                'p1_prob': prob,
                'winner': winner[1],
                'winner_seed': winner[0],
            })

        results.append({'round': round_code, 'round_name': round_name,
                        'matches': round_results})
        current_round = next_round

    return results


def print_predictions(results):
    """Pretty-print tournament simulation results."""
    print()
    for r in results:
        print(f"{'═' * 60}")
        print(f"  {r['round_name']}")
        print(f"{'═' * 60}")
        for m in r['matches']:
            s1 = f"[{m['p1_seed']}]" if m['p1_seed'] > 0 else ""
            s2 = f"[{m['p2_seed']}]" if m['p2_seed'] > 0 else ""
            prob = m['p1_prob']
            winner = m['winner']
            is_p1 = winner == m['p1_name']
            arrow = "◀" if is_p1 else " "
            arrow2 = " " if is_p1 else "▶"
            print(f"  {arrow} {s1:>5s} {m['p1_name']:<24s} {prob*100:5.1f}%  vs  "
                  f"{(1-prob)*100:5.1f}%  {m['p2_name']:<24s} {s2:<5s} {arrow2}")
        print()


def predict_single_matchup(tracker, model, player1, player2,
                           surface='Hard', round_code='QF'):
    """Predict a single matchup and print details."""
    p1_id = tracker.find_player(player1)
    p2_id = tracker.find_player(player2)

    if not p1_id:
        print(f"Player not found: {player1}")
        return
    if not p2_id:
        print(f"Player not found: {player2}")
        return

    p1_name = tracker.player_info.get(p1_id, {}).get('name', player1)
    p2_name = tracker.player_info.get(p2_id, {}).get('name', player2)

    row = tracker.build_feature_row(
        p1_id, p2_id, surface=surface, round_code=round_code,
        tourney_level='PM', tourney_name='Miami',
        reference_date='2026-03-19')

    feature_row = pd.DataFrame([row])[FEATURE_COLS]
    prob = model.predict_proba(feature_row)[0][1]

    print(f"\n{'═' * 50}")
    print(f"  MIAMI 2026  |  {round_code}")
    print(f"{'═' * 50}")
    print(f"  {p1_name:<28s} {prob*100:5.1f}%")
    print(f"  {p2_name:<28s} {(1-prob)*100:5.1f}%")
    print(f"{'─' * 50}")

    # Key factors
    p1_elo = tracker.elo.get(p1_id, 1500)
    p2_elo = tracker.elo.get(p2_id, 1500)
    p1_selo = tracker.surface_elo.get('Hard', {}).get(p1_id, 1500)
    p2_selo = tracker.surface_elo.get('Hard', {}).get(p2_id, 1500)
    h2h_1 = tracker.h2h[p1_id][p2_id]
    h2h_2 = tracker.h2h[p2_id][p1_id]

    print(f"  Overall Elo:  {p1_elo:.0f}  vs  {p2_elo:.0f}")
    print(f"  Hard Elo:     {p1_selo:.0f}  vs  {p2_selo:.0f}")
    print(f"  H2H:          {h2h_1}-{h2h_2}")
    print(f"  Win streak:   {tracker.win_streak.get(p1_id, 0)} vs {tracker.win_streak.get(p2_id, 0)}")
    print()


# ═══════════════════════════════════════════════════════════════
# JSON export
# ═══════════════════════════════════════════════════════════════

def _name_match(a, b):
    """Fuzzy name match for CSV vs draw names."""
    if not a or not b:
        return False
    la, lb = a.lower(), b.lower()
    if la == lb:
        return True
    # Last name match
    last_a, last_b = la.split()[-1], lb.split()[-1]
    if len(last_a) > 2 and last_a == last_b:
        return True
    # Substring
    if la in lb or lb in la:
        return True
    return False


def export_prediction_json(results, draw, actual_results=None, model_info=None,
                           output_path='predictions_miami.json', mode='pre'):
    """Export simulation results as PredictionData JSON for the website.

    Reconstructs BYE matches from the draw (simulate_tournament skips them)
    and interleaves them in bracket order so the frontend can render properly.
    """
    rounds_json = {}

    # Build the full bracket round by round, re-inserting BYEs
    current_draw = list(draw)  # 128 entries for R128
    round_codes = ['R128', 'R64', 'R32', 'R16', 'QF', 'SF', 'F']

    for ri, round_code in enumerate(round_codes):
        sim_round = next((r for r in results if r['round'] == round_code), None)
        sim_matches = list(sim_round['matches']) if sim_round else []
        sim_idx = 0

        round_matches = []
        next_draw = []

        for i in range(0, len(current_draw), 2):
            if i + 1 >= len(current_draw):
                next_draw.append(current_draw[i])
                continue

            s1, name1, pid1 = current_draw[i]
            s2, name2, pid2 = current_draw[i + 1]

            if pid1 is None or pid2 is None:
                # BYE match
                is_p1_bye = pid1 is None
                winner_side = "p2" if is_p1_bye else "p1"
                round_matches.append({
                    'p1': {'name': name1, 'seed': s1 or None, 'prob': 0.0 if is_p1_bye else 100.0},
                    'p2': {'name': name2, 'seed': s2 or None, 'prob': 100.0 if is_p1_bye else 0.0},
                    'predicted_winner': winner_side,
                    'is_bye': True,
                })
                next_draw.append(current_draw[i + 1] if is_p1_bye else current_draw[i])
            elif sim_idx < len(sim_matches):
                m = sim_matches[sim_idx]
                sim_idx += 1
                p1_prob = round(m['p1_prob'] * 100, 1)
                p2_prob = round((1 - m['p1_prob']) * 100, 1)
                pred_winner = 'p1' if m['winner'] == m['p1_name'] else 'p2'
                match_json = {
                    'p1': {'name': m['p1_name'], 'seed': m['p1_seed'] or None, 'prob': p1_prob},
                    'p2': {'name': m['p2_name'], 'seed': m['p2_seed'] or None, 'prob': p2_prob},
                    'predicted_winner': pred_winner,
                }
                if m.get('source') == 'actual':
                    match_json['source'] = 'actual'
                round_matches.append(match_json)
                # Advance the winner
                winner = current_draw[i] if m['winner'] == name1 else current_draw[i + 1]
                next_draw.append(winner)
            else:
                # Fallback: shouldn't happen, but advance by seed
                next_draw.append(current_draw[i])

        rounds_json[round_code] = round_matches
        current_draw = next_draw

    # Find champion
    final_matches = rounds_json.get('F', [])
    if final_matches:
        fm = final_matches[0]
        champ = fm['p1']['name'] if fm['predicted_winner'] == 'p1' else fm['p2']['name']
        champ_prob = fm['p1']['prob'] if fm['predicted_winner'] == 'p1' else fm['p2']['prob']
    else:
        champ, champ_prob = 'Unknown', 0.0

    data = {
        'tournament': 'Miami Open 2026',
        'surface': 'Hard',
        'draw_size': 128,
        'predicted_champion': champ.upper(),
        'champion_prob': champ_prob,
        'rounds': rounds_json,
        'model': model_info or {'name': 'CatBoost', 'features': 55, 'accuracy': 67.4, 'auc': 0.738},
        'actual_results': actual_results or {},
    }
    if mode == 'live':
        data['mode'] = 'live'
        data['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M')

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"\n  Saved predictions to {output_path}")
    print(f"  Champion: {champ} ({champ_prob}%)")
    return data


def _load_actual_results(csv_path='data/wta_matches_2026.csv', tourney='Miami Open'):
    """Load actual match results from CSV. Returns {round: {winner_name: 'W'}}."""
    actual = {}
    try:
        df = pd.read_csv(csv_path)
        miami = df[df['tourney_name'] == tourney]
        for _, row in miami.iterrows():
            rnd = row['round']
            actual.setdefault(rnd, {})[row['winner_name']] = 'W'
    except FileNotFoundError:
        pass
    return actual


def _build_actual_lookup(csv_path='data/wta_matches_2026.csv', tourney='Miami Open'):
    """Build lookup of actual match results: (round, frozenset({w, l})) -> winner_name."""
    lookup = {}
    try:
        df = pd.read_csv(csv_path)
        miami = df[df['tourney_name'] == tourney]
        for _, row in miami.iterrows():
            key = (row['round'], frozenset([row['winner_name'].lower(), row['loser_name'].lower()]))
            lookup[key] = row['winner_name']
    except FileNotFoundError:
        pass
    return lookup


def simulate_live_tournament(tracker, model, draw, actual_lookup, **kwargs):
    """Simulate tournament using actual results where available, model predictions otherwise.

    Same interface as simulate_tournament but checks actual_lookup before predicting.
    Actual matches get source='actual', predicted matches get source='predicted'.
    """
    current_round = [(s, name, pid) for s, name, pid in draw]
    round_names = [
        ('R128', 'ROUND OF 128'), ('R64', 'ROUND OF 64'),
        ('R32', 'ROUND OF 32'), ('R16', 'ROUND OF 16'),
        ('QF', 'QUARTERFINALS'), ('SF', 'SEMIFINALS'), ('F', 'FINAL'),
    ]

    surface = kwargs.get('surface', 'Hard')
    tourney_level = kwargs.get('tourney_level', 'PM')
    tourney_name = kwargs.get('tourney_name', 'Miami')
    reference_date = kwargs.get('reference_date', datetime.now().strftime('%Y-%m-%d'))

    results = []
    for round_code, round_name in round_names:
        round_results = []
        next_round = []

        for i in range(0, len(current_round), 2):
            if i + 1 >= len(current_round):
                next_round.append(current_round[i])
                continue

            s1, name1, pid1 = current_round[i]
            s2, name2, pid2 = current_round[i + 1]

            # Handle BYEs
            if pid1 is None:
                next_round.append(current_round[i + 1])
                continue
            if pid2 is None:
                next_round.append(current_round[i])
                continue

            # Check for actual result
            key = (round_code, frozenset([name1.lower(), name2.lower()]))
            actual_winner = actual_lookup.get(key)

            # Also try fuzzy matching
            if not actual_winner:
                for (rnd, names), winner in actual_lookup.items():
                    if rnd != round_code:
                        continue
                    name_list = list(names)
                    if len(name_list) == 2:
                        if ((_name_match(name1, name_list[0]) and _name_match(name2, name_list[1])) or
                            (_name_match(name1, name_list[1]) and _name_match(name2, name_list[0]))):
                            actual_winner = winner
                            break

            if actual_winner:
                # Use actual result
                if _name_match(actual_winner, name1):
                    winner_entry = current_round[i]
                    prob = 1.0
                else:
                    winner_entry = current_round[i + 1]
                    prob = 0.0

                next_round.append(winner_entry)
                round_results.append({
                    'p1_seed': s1, 'p1_name': name1,
                    'p2_seed': s2, 'p2_name': name2,
                    'p1_prob': prob,
                    'winner': winner_entry[1],
                    'winner_seed': winner_entry[0],
                    'source': 'actual',
                })
                continue

            # No actual result — use model prediction
            p1_id = pid1 if pid1 and pid1 > 0 else tracker.find_player(name1)
            p2_id = pid2 if pid2 and pid2 > 0 else tracker.find_player(name2)

            if not p1_id or not p2_id:
                winner = current_round[i] if s1 < s2 else current_round[i + 1]
                next_round.append(winner)
                round_results.append({
                    'p1_seed': s1, 'p1_name': name1,
                    'p2_seed': s2, 'p2_name': name2,
                    'p1_prob': 0.5, 'winner': winner[1],
                    'winner_seed': winner[0],
                    'source': 'predicted', 'note': 'player not found',
                })
                continue

            row = tracker.build_feature_row(
                p1_id, p2_id, surface=surface, round_code=round_code,
                tourney_level=tourney_level, tourney_name=tourney_name,
                reference_date=reference_date)

            feature_row = pd.DataFrame([row])[FEATURE_COLS]
            prob = model.predict_proba(feature_row)[0][1]

            winner = current_round[i] if prob >= 0.5 else current_round[i + 1]
            next_round.append(winner)

            round_results.append({
                'p1_seed': s1, 'p1_name': name1,
                'p2_seed': s2, 'p2_name': name2,
                'p1_prob': prob,
                'winner': winner[1],
                'winner_seed': winner[0],
                'source': 'predicted',
            })

        results.append({'round': round_code, 'round_name': round_name,
                        'matches': round_results})
        current_round = next_round

    return results


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Miami 2026 Predictions')
    parser.add_argument('--matchup', nargs=2, metavar='PLAYER',
                        help='Predict single matchup: --matchup "Sabalenka" "Gauff"')
    parser.add_argument('--round', default='QF',
                        help='Round for single matchup (F, SF, QF, R16)')
    parser.add_argument('--card', action='store_true',
                        help='Generate prediction card image')
    parser.add_argument('--bracket', action='store_true',
                        help='Generate bracket-style draw image')
    parser.add_argument('--json', type=str, metavar='PATH',
                        help='Export predictions as JSON (for website)')
    parser.add_argument('--live', action='store_true',
                        help='Live mode: use actual results + fresh predictions for remaining')
    parser.add_argument('--cutoff', type=str, default=None,
                        help='Training data cutoff date (YYYY-MM-DD). Default: 2026-03-19, or today for --live')
    args = parser.parse_args()

    # Resolve cutoff date
    if args.cutoff:
        cutoff = args.cutoff
    elif args.live:
        cutoff = datetime.now().strftime('%Y-%m-%d')
    else:
        cutoff = '2026-03-19'

    # Step 1: Load and process all data
    print("Loading match data...")
    matches = load_matches(start_year=1985, end_year=2026)
    players_df = load_players()
    print(f"  {len(matches):,} matches loaded")

    print("Computing features...")
    matches = compute_elo(matches)
    matches = compute_rolling_win_pct(matches)
    matches = compute_head_to_head(matches)
    matches = compute_rolling_serve_stats(matches)
    matches = compute_momentum(matches)
    matches = compute_advanced_features(matches)
    matches = compute_ibm_features(matches)

    # Step 2: Build feature matrix and train model
    print("Building feature matrix...")
    fm = build_feature_matrix(matches)
    train = fm[fm['tourney_date'] < cutoff]
    print(f"  Training on {len(train):,} matches (cutoff: {cutoff})")

    print("Training CatBoost...")
    model = train_model(train)

    # Step 3: Build player state tracker
    print("Building player state tracker...")
    tracker = PlayerStateTracker(matches, players_df)
    print(f"  Tracked {len(tracker.elo)} players with Elo ratings")

    # Step 4: Predict
    results = None
    draw = None

    if args.matchup:
        predict_single_matchup(tracker, model, args.matchup[0], args.matchup[1],
                               round_code=args.round)
    else:
        # Build from official draw
        print("Loading official Miami 2026 draw (128 players)...")
        draw = build_draw_from_official(tracker)
        found = sum(1 for s, n, pid in draw if pid is not None)
        not_found = [n for s, n, pid in draw if pid is None and n != "BYE"]
        print(f"  {found} players matched, {len(not_found)} not found in database")
        if not_found:
            print(f"  Missing: {', '.join(not_found[:10])}")

        if args.live:
            print(f"\n{'═' * 60}")
            print(f"  MIAMI OPEN 2026 — LIVE PREDICTIONS")
            print(f"  Actual results + model predictions for remaining")
            print(f"{'═' * 60}")

            actual_lookup = _build_actual_lookup()
            print(f"  {len(actual_lookup)} actual match results loaded")
            results = simulate_live_tournament(
                tracker, model, draw, actual_lookup,
                reference_date=cutoff)
        else:
            print(f"\n{'═' * 60}")
            print(f"  MIAMI OPEN 2026 — MODEL PREDICTIONS")
            print(f"  Official 128 draw — R128 to Final")
            print(f"{'═' * 60}")

            results = simulate_tournament(
                tracker, model, draw=draw,
                reference_date=cutoff)

        print_predictions(results)

        # Print predicted champion
        final = results[-1]['matches'][0]
        champ = final['winner']
        print(f"  ♛  PREDICTED CHAMPION: {champ.upper()}")
        print()

    # JSON export
    if args.json and results and draw:
        actual_results = _load_actual_results() if not args.live else {}
        export_prediction_json(
            results, draw,
            actual_results=actual_results,
            output_path=args.json,
            mode='live' if args.live else 'pre',
        )

    # Optionally generate card / bracket
    if args.card and results:
        _generate_prediction_card(tracker, model, results)
    if args.bracket and results:
        _generate_bracket_png(results)


def _generate_prediction_card(tracker, model, results):
    """Generate a full-bracket visual prediction card for social media.

    Shows all rounds from R128 to Final. Early rounds (R128, R64) show
    only seeded-player matches and upsets; R32 onward shown in full.
    """
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent / 'social'))
    from styles import EDITORIAL
    from generate_posts import (
        CARD_W, DPI, OUTPUT_DIR,
        declutter_ax, apply_theme, add_accent_bar,
        add_logo_watermark, add_date_stamp, add_kicker, stamp_logo,
    )
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    t = apply_theme(EDITORIAL)
    bg = t["NAVY_BG"]

    # Build round data — find which results correspond to which round
    round_data = {r['round']: r['matches'] for r in results}

    # For the card, show R32 (16 matches), R16 (8), QF (4), SF (2), F (1) = 31 matches
    # Plus a summary line for R128/R64 upset count
    card_h = 18.0
    fig = plt.figure(figsize=(CARD_W, card_h), dpi=DPI)
    ax = fig.add_axes([0.03, 0.02, 0.94, 0.96])
    declutter_ax(ax)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])

    # Header
    ax.text(0.02, 0.98, 'MIAMI 2026', fontsize=10, color=t["ACCENT"], fontweight='bold')
    ax.text(0.02, 0.958, 'PREDICTED BRACKET', fontsize=28, fontweight='bold',
            color=t["PRIMARY_TEXT"])
    ax.text(0.02, 0.943, 'CatBoost model  |  55 features  |  67% test accuracy  |  128 draw',
            fontsize=9, color=t["MUTED_TEXT"])

    # Helper to format seed label
    def seed_label(seed):
        if seed > 0:
            return f"[{seed}]"
        return ""

    # Helper to draw a match row
    def draw_match(y, m, fontsize=10, name_fontsize=11):
        p1_prob = m['p1_prob']
        is_p1_winner = m['winner'] == m['p1_name']
        w_color = t["ACCENT"]
        l_color = t["MUTED_TEXT"]
        s1 = seed_label(m['p1_seed'])
        s2 = seed_label(m['p2_seed'])
        ax.text(0.02, y, s1, fontsize=fontsize - 1,
                color=w_color if is_p1_winner else l_color, fontweight='bold')
        ax.text(0.07, y, m['p1_name'], fontsize=name_fontsize,
                color=t["PRIMARY_TEXT"] if is_p1_winner else t["MUTED_TEXT"],
                fontweight='bold' if is_p1_winner else 'normal')
        ax.text(0.35, y, f"{p1_prob*100:.0f}%", fontsize=fontsize,
                color=w_color if is_p1_winner else l_color)
        ax.text(0.41, y, 'vs', fontsize=fontsize - 1, color=t["MUTED_TEXT"])
        ax.text(0.46, y, f"{(1-p1_prob)*100:.0f}%", fontsize=fontsize,
                color=w_color if not is_p1_winner else l_color)
        ax.text(0.52, y, m['p2_name'], fontsize=name_fontsize,
                color=t["PRIMARY_TEXT"] if not is_p1_winner else t["MUTED_TEXT"],
                fontweight='bold' if not is_p1_winner else 'normal')
        ax.text(0.80, y, s2, fontsize=fontsize - 1,
                color=w_color if not is_p1_winner else l_color, fontweight='bold')

    y = 0.925

    # ── R128 & R64 summary ──
    early_rounds = ['R128', 'R64']
    upsets = []
    for rcode in early_rounds:
        if rcode in round_data:
            for m in round_data[rcode]:
                # An upset = a seeded player (seed > 0) loses
                loser_seed = m['p1_seed'] if m['winner'] != m['p1_name'] else m['p2_seed']
                loser_name = m['p1_name'] if m['winner'] != m['p1_name'] else m['p2_name']
                if loser_seed > 0:
                    upsets.append(f"[{loser_seed}] {loser_name} ({rcode})")

    ax.text(0.02, y, 'EARLY ROUNDS (R128\u2013R64)', fontsize=8,
            color=t["MUTED_TEXT"], fontweight='bold')
    ax.plot([0.02, 0.45], [y - 0.006, y - 0.006], color=t["ACCENT"],
            alpha=0.25, linewidth=0.7)
    y -= 0.016
    if upsets:
        upset_text = f"{len(upsets)} seed(s) eliminated: " + ", ".join(upsets[:5])
        if len(upsets) > 5:
            upset_text += f" +{len(upsets) - 5} more"
    else:
        upset_text = "All seeds advanced to R32"
    ax.text(0.02, y, upset_text, fontsize=7.5, color=t["MUTED_TEXT"], style='italic')
    y -= 0.02

    # ── ROUND OF 32 ── (16 matches)
    if 'R32' in round_data:
        ax.text(0.02, y, 'ROUND OF 32', fontsize=8, color=t["MUTED_TEXT"], fontweight='bold')
        ax.plot([0.02, 0.45], [y - 0.006, y - 0.006], color=t["ACCENT"],
                alpha=0.25, linewidth=0.7)
        for m in round_data['R32']:
            y -= 0.021
            draw_match(y, m, fontsize=8, name_fontsize=9)
        y -= 0.016

    # ── ROUND OF 16 ── (8 matches)
    if 'R16' in round_data:
        ax.text(0.02, y, 'ROUND OF 16', fontsize=8, color=t["MUTED_TEXT"], fontweight='bold')
        ax.plot([0.02, 0.45], [y - 0.006, y - 0.006], color=t["ACCENT"],
                alpha=0.25, linewidth=0.7)
        for m in round_data['R16']:
            y -= 0.025
            draw_match(y, m, fontsize=9, name_fontsize=10)
        y -= 0.016

    # ── QUARTERFINALS ── (4 matches)
    if 'QF' in round_data:
        ax.text(0.02, y, 'QUARTERFINALS', fontsize=8, color=t["MUTED_TEXT"], fontweight='bold')
        ax.plot([0.02, 0.45], [y - 0.006, y - 0.006], color=t["ACCENT"],
                alpha=0.25, linewidth=0.7)
        for m in round_data['QF']:
            y -= 0.028
            draw_match(y, m, fontsize=10, name_fontsize=11)
        y -= 0.016

    # ── SEMIFINALS ── (2 matches)
    if 'SF' in round_data:
        ax.text(0.02, y, 'SEMIFINALS', fontsize=8, color=t["MUTED_TEXT"], fontweight='bold')
        ax.plot([0.02, 0.45], [y - 0.006, y - 0.006], color=t["ACCENT"],
                alpha=0.25, linewidth=0.7)
        for m in round_data['SF']:
            y -= 0.030
            draw_match(y, m, fontsize=11, name_fontsize=12)
        y -= 0.016

    # ── FINAL ──
    if 'F' in round_data:
        final = round_data['F'][0]
        ax.text(0.02, y, 'FINAL', fontsize=8, color=t["MUTED_TEXT"], fontweight='bold')
        ax.plot([0.02, 0.45], [y - 0.006, y - 0.006], color=t["ACCENT"],
                alpha=0.25, linewidth=0.7)
        y -= 0.032
        draw_match(y, final, fontsize=12, name_fontsize=14)

        # ── Champion callout ──
        champ = final['winner']
        box_y = max(y - 0.06, 0.012)
        rect = mpatches.FancyBboxPatch(
            (0.52, box_y), 0.45, 0.04, transform=ax.transAxes,
            boxstyle="round,pad=0.012", facecolor=t["ACCENT"], alpha=0.08,
            edgecolor=t["ACCENT"], linewidth=0.5, zorder=3)
        ax.add_patch(rect)
        ax.text(0.545, box_y + 0.015, 'PREDICTED CHAMPION', fontsize=8,
                color=t["MUTED_TEXT"], fontweight='bold')
        ax.text(0.74, box_y + 0.015, champ.upper(), fontsize=13,
                color=t["ACCENT"], fontweight='bold')

    add_kicker(ax, 'Prediction.', t, x=0.02, y=max(y - 0.06, 0.01))
    add_accent_bar(fig, t); add_logo_watermark(fig, t); add_date_stamp(fig, t)

    out = OUTPUT_DIR / 'prediction_miami_editorial.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none')
    plt.close(fig)
    stamp_logo(out, EDITORIAL)
    print(f"  Saved prediction card: {out}")


def _generate_bracket_png(results):
    """Generate bracket-style draw as two images (top half + bottom half)."""
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent / 'social'))
    from styles import EDITORIAL
    from generate_posts import (
        DPI, OUTPUT_DIR, apply_theme, stamp_logo,
    )
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = apply_theme(EDITORIAL)
    bg = t["NAVY_BG"]

    # ── Build bracket rounds ──
    bracket = []
    r0 = [(seed, name, None) for _, seed, name in MIAMI_DRAW]
    bracket.append(r0)

    for r in results:
        prev = bracket[-1]
        current = []
        mi = 0
        for i in range(0, len(prev), 2):
            s1, n1 = prev[i][0], prev[i][1]
            s2, n2 = prev[i + 1][0], prev[i + 1][1]
            if n1 == "BYE":
                current.append((s2, n2, None))
            elif n2 == "BYE":
                current.append((s1, n1, None))
            else:
                m = r['matches'][mi]
                w = m['winner']
                ws = m.get('winner_seed', 0)
                prob = m['p1_prob'] if w == m['p1_name'] else 1 - m['p1_prob']
                current.append((ws, w, prob))
                mi += 1
        bracket.append(current)

    champion = results[-1]['matches'][0]['winner']
    champ_seed = results[-1]['matches'][0].get('winner_seed', 0)
    final_match = results[-1]['matches'][0]

    # bracket[0]=128, [1]=64, [2]=32, [3]=16, [4]=8, [5]=4, [6]=2, [7] would be champion
    # Rounds:  R128    R64    R32    R16    QF     SF     F

    # ── Split into top half (entries 0-63) and bottom half (entries 64-127) ──
    # Top half: draw positions 1-64 → bracket[0][0:64]
    # Bottom half: draw positions 65-128 → bracket[0][64:128]
    # Each half has its own bracket tree through to the SF.
    # The Final connects the two halves.

    def _build_half_bracket(bracket_full, start, end):
        """Extract one half of the bracket tree, stopping at SF winner (1 entry)."""
        half = []
        half.append(bracket_full[0][start:end])
        s, e = start, end
        for ri in range(1, len(bracket_full)):
            s //= 2
            e //= 2
            if s >= e:
                break
            half.append(bracket_full[ri][s:e])
            if e - s == 1:  # reached the SF winner
                break
        return half

    top_bracket = _build_half_bracket(bracket, 0, 64)
    bot_bracket = _build_half_bracket(bracket, 64, 128)

    # Column layout
    x_text = [0.00, 0.13, 0.27, 0.40, 0.54, 0.68, 0.82]
    x_brak = [0.12, 0.26, 0.39, 0.53, 0.67, 0.81]
    round_labels_top = ['R128', 'R64', 'R32', 'R16', 'QF', 'SF', '']
    round_labels_bot = ['R128', 'R64', 'R32', 'R16', 'QF', 'SF', '']
    font_sizes = [7, 7.5, 8.5, 9.5, 11, 13, 15]

    def _render_half(half_bracket, half_label, subtitle, out_path):
        n = 64  # entries in this half

        # Y-positions
        y_pos = []
        y0 = [n - 1 - i for i in range(n)]
        y_pos.append(y0)
        for ri in range(1, len(half_bracket)):
            prev_y = y_pos[-1]
            curr_y = [(prev_y[2 * i] + prev_y[2 * i + 1]) / 2
                      for i in range(len(prev_y) // 2)]
            y_pos.append(curr_y)

        n_rounds = len(half_bracket)

        fig_w, fig_h = 28, 24
        render_dpi = 150
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-3, n + 4)
        ax.axis('off')
        fig.patch.set_facecolor(bg)
        ax.set_facecolor(bg)

        # Header
        ax.text(0.00, n + 3, 'MIAMI OPEN 2026', fontsize=11,
                color=t["ACCENT"], fontweight='bold')
        ax.text(0.00, n + 1.5, f'PREDICTED BRACKET — {half_label}',
                fontsize=24, fontweight='bold', color=t["PRIMARY_TEXT"])
        ax.text(0.00, n + 0.3, subtitle,
                fontsize=9, color=t["MUTED_TEXT"])

        # Round column headers
        labels = round_labels_top if half_label == 'TOP HALF' else round_labels_bot
        for i in range(min(n_rounds, len(labels))):
            if labels[i]:
                ax.text(x_text[i], n - 0.2, labels[i],
                        fontsize=7, fontweight='bold', color=t["MUTED_TEXT"])

        # Bracket lines
        line_col = t["ACCENT"]
        for ri in range(min(n_rounds - 1, len(x_brak))):
            ys = y_pos[ri]
            xb = x_brak[ri]
            xn = x_text[ri + 1]
            for i in range(0, len(ys), 2):
                y_top, y_bot = ys[i], ys[i + 1]
                y_mid = (y_top + y_bot) / 2
                ax.plot([xb, xb], [y_top, y_bot],
                        color=line_col, alpha=0.15, linewidth=0.7)
                ax.plot([xb - 0.005, xb], [y_top, y_top],
                        color=line_col, alpha=0.15, linewidth=0.7)
                ax.plot([xb - 0.005, xb], [y_bot, y_bot],
                        color=line_col, alpha=0.15, linewidth=0.7)
                ax.plot([xb, xn - 0.004], [y_mid, y_mid],
                        color=line_col, alpha=0.15, linewidth=0.7)

        # Entries
        for ri in range(n_rounds):
            entries = half_bracket[ri]
            ys = y_pos[ri]
            x = x_text[min(ri, len(x_text) - 1)]
            fs = font_sizes[min(ri, len(font_sizes) - 1)]

            for j, entry in enumerate(entries):
                seed, name, prob = entry
                y = ys[j]

                if name == "BYE":
                    ax.text(x + 0.004, y, 'BYE', fontsize=5.5, color='#C0C0C0',
                            style='italic', va='center')
                    continue

                seed_str = f"[{seed}] " if seed > 0 else ""
                if prob is not None and ri >= 1:
                    label = f"{seed_str}{name}  {prob * 100:.0f}%"
                else:
                    label = f"{seed_str}{name}"

                color = t["PRIMARY_TEXT"]
                fw = 'bold' if seed > 0 else 'normal'
                ax.text(x + 0.004, y, label, fontsize=fs, color=color,
                        fontweight=fw, va='center')

        # SF winner → Final callout (placed below the bracket)
        if n_rounds >= 7 and len(half_bracket[-1]) == 1:
            sf_winner = half_bracket[-1][0]
            seed_str = f"[{sf_winner[0]}] " if sf_winner[0] > 0 else ""
            prob_str = f"  {sf_winner[2]*100:.0f}%" if sf_winner[2] is not None else ""
            ax.text(0.54, -2.0, '→ FINAL', fontsize=10,
                    color=t["MUTED_TEXT"], fontweight='bold', va='center')
            ax.text(0.60, -2.0, f"{seed_str}{sf_winner[1]}{prob_str}",
                    fontsize=14, fontweight='bold', color=t["ACCENT"], va='center')

        # Accent bar
        ax.plot([0, 0.04], [n + 4.2, n + 4.2],
                color=t["ACCENT"], linewidth=4, solid_capstyle='butt')

        fig.savefig(out_path, dpi=render_dpi, facecolor=bg, edgecolor='none',
                    bbox_inches='tight', pad_inches=0.4)
        plt.close(fig)
        stamp_logo(out_path, EDITORIAL)

    subtitle = 'CatBoost model  |  55 features  |  67% accuracy  |  Official 128 draw'

    # Render top half
    out_top = OUTPUT_DIR / 'prediction_miami_bracket_top.png'
    _render_half(top_bracket, 'TOP HALF', subtitle, out_top)
    print(f"  Saved bracket (top):    {out_top}")

    # Render bottom half
    out_bot = OUTPUT_DIR / 'prediction_miami_bracket_bottom.png'
    _render_half(bot_bracket, 'BOTTOM HALF', subtitle, out_bot)
    print(f"  Saved bracket (bottom): {out_bot}")

    # ── Final matchup card ──
    fig_w, fig_h = 28, 4.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    ax.text(0.02, 0.88, 'MIAMI 2026  —  PREDICTED FINAL', fontsize=12,
            color=t["ACCENT"], fontweight='bold')
    ax.plot([0.02, 0.25], [0.82, 0.82], color=t["ACCENT"], alpha=0.25, linewidth=0.7)

    p1_prob = final_match['p1_prob']
    is_p1 = final_match['winner'] == final_match['p1_name']
    s1 = f"[{final_match['p1_seed']}] " if final_match['p1_seed'] > 0 else ""
    s2 = f"[{final_match['p2_seed']}] " if final_match['p2_seed'] > 0 else ""
    w_col, l_col = t["ACCENT"], t["MUTED_TEXT"]

    ax.text(0.02, 0.55, f"{s1}{final_match['p1_name']}", fontsize=22,
            fontweight='bold', color=t["PRIMARY_TEXT"] if is_p1 else t["MUTED_TEXT"])
    ax.text(0.35, 0.55, f"{p1_prob*100:.0f}%", fontsize=18,
            color=w_col if is_p1 else l_col)
    ax.text(0.43, 0.55, 'vs', fontsize=14, color=t["MUTED_TEXT"])
    ax.text(0.50, 0.55, f"{(1-p1_prob)*100:.0f}%", fontsize=18,
            color=w_col if not is_p1 else l_col)
    ax.text(0.58, 0.55, f"{s2}{final_match['p2_name']}", fontsize=22,
            fontweight='bold', color=t["PRIMARY_TEXT"] if not is_p1 else t["MUTED_TEXT"])

    champ_label = f"[{champ_seed}] " if champ_seed > 0 else ""
    ax.text(0.02, 0.15, f"♛  PREDICTED CHAMPION:  {champ_label}{champion.upper()}",
            fontsize=20, fontweight='bold', color=t["ACCENT"])

    ax.plot([0, 0.04], [0.98, 0.98], color=t["ACCENT"], linewidth=4,
            solid_capstyle='butt')

    out_final = OUTPUT_DIR / 'prediction_miami_bracket_final.png'
    fig.savefig(out_final, dpi=150, facecolor=bg, edgecolor='none',
                bbox_inches='tight', pad_inches=0.4)
    plt.close(fig)
    stamp_logo(out_final, EDITORIAL)
    print(f"  Saved bracket (final):  {out_final}")


if __name__ == '__main__':
    main()
