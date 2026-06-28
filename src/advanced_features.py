"""Advanced features derived from existing Sackmann match data.

No external scraping needed — all computed from score strings, dates,
rankings, and Elo histories already in the match files.

Feature groups:
1. Score-based: tiebreak record, comeback rate, decisive set win rate,
   dominance score, retirement rate
2. Career trajectory: Elo slope, ranking trajectory
3. Fatigue: total games in last 7/14 days, 3-set match count,
   tournament depth
4. Venue: player's historical win rate at this tournament
"""

import re
import numpy as np
import pandas as pd
from collections import defaultdict, deque


# ---------------------------------------------------------------------------
# Score parsing utilities
# ---------------------------------------------------------------------------

def _parse_score(score_str):
    """Parse a Sackmann score string into structured data.

    Returns dict with:
        sets: list of (winner_games, loser_games) tuples
        tiebreaks: number of tiebreak sets
        total_games: total games played
        is_retirement: bool
        is_walkover: bool
        n_sets: number of sets played
        winner_sets: sets won by winner
        loser_sets: sets won by loser
        is_straight_sets: bool
        comeback: bool (winner lost 1st set but won match)
        decisive_set: bool (went to final set)
    """
    if pd.isna(score_str) or not score_str:
        return None

    score_str = str(score_str).strip()

    is_ret = bool(re.search(r"RET|Ret|ret", score_str))
    is_wo = bool(re.search(r"W/O|w/o|WO|Walkover|DEF", score_str))

    if is_wo:
        return {"is_walkover": True, "is_retirement": False, "sets": [],
                "tiebreaks": 0, "total_games": 0, "n_sets": 0,
                "winner_sets": 0, "loser_sets": 0, "is_straight_sets": False,
                "comeback": False, "decisive_set": False}

    # Extract set scores: "6-4 7-6(5) 3-6 6-2" -> [(6,4), (7,6), (3,6), (6,2)]
    set_pattern = re.findall(r"(\d+)-(\d+)", score_str)
    if not set_pattern:
        return None

    sets = [(int(w), int(l)) for w, l in set_pattern]
    tiebreaks = sum(1 for w, l in sets if (w == 7 and l == 6) or (w == 6 and l == 7))
    total_games = sum(w + l for w, l in sets)

    winner_sets = sum(1 for w, l in sets if w > l)
    loser_sets = sum(1 for w, l in sets if l > w)

    # Best of 3: straight sets = 2-0
    is_straight = loser_sets == 0
    # Comeback: winner lost the 1st set but won the match
    comeback = len(sets) > 0 and sets[0][0] < sets[0][1] and winner_sets > loser_sets
    # Decisive set: went to 3rd set in best-of-3
    decisive = loser_sets >= 1 and winner_sets >= 2

    return {
        "sets": sets,
        "tiebreaks": tiebreaks,
        "total_games": total_games,
        "is_retirement": is_ret,
        "is_walkover": is_wo,
        "n_sets": len(sets),
        "winner_sets": winner_sets,
        "loser_sets": loser_sets,
        "is_straight_sets": is_straight,
        "comeback": comeback,
        "decisive_set": decisive,
    }


# ---------------------------------------------------------------------------
# Feature computation (all iterate chronologically, no leakage)
# ---------------------------------------------------------------------------

HISTORY_WINDOW = 20  # matches to look back for rolling stats


def compute_advanced_features(matches):
    """Compute all advanced features in a single chronological pass.

    Adds winner_/loser_ prefixed columns for each feature.
    All values recorded BEFORE updating with current match (no leakage).
    """
    # Accumulators per player
    tiebreak_history = defaultdict(lambda: deque(maxlen=30))  # (won_tb, lost_tb) bools
    comeback_history = defaultdict(lambda: deque(maxlen=HISTORY_WINDOW))  # bools
    decisive_history = defaultdict(lambda: deque(maxlen=HISTORY_WINDOW))  # (played, won)
    dominance_history = defaultdict(lambda: deque(maxlen=HISTORY_WINDOW))  # game margins
    retirement_history = defaultdict(lambda: deque(maxlen=50))  # bools (did they retire)
    games_history = defaultdict(list)  # (date, total_games) for fatigue
    three_set_history = defaultdict(list)  # dates of 3-set matches
    elo_history = defaultdict(lambda: deque(maxlen=12))  # recent Elo values for slope
    rank_history = defaultdict(lambda: deque(maxlen=6))  # recent rank values
    venue_record = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # venue[player] -> [wins, losses]

    # Output arrays
    out = {}
    feature_names = [
        "tiebreak_win_pct", "comeback_rate", "decisive_set_win_pct",
        "dominance_score", "retirement_rate",
        "elo_slope", "rank_momentum",
        "games_last7d", "games_last14d", "three_set_pct_last10",
        "venue_win_pct",
    ]
    for fn in feature_names:
        out[f"winner_{fn}"] = []
        out[f"loser_{fn}"] = []

    for _, row in matches.iterrows():
        wid = row["winner_id"]
        lid = row["loser_id"]
        date = row["tourney_date"]
        tourney = row.get("tourney_name", "")

        parsed = _parse_score(row.get("score", ""))

        # ---- Record pre-match features (before updating) ----

        for pid, prefix in [(wid, "winner"), (lid, "loser")]:
            # Tiebreak win %
            tb_hist = tiebreak_history[pid]
            if len(tb_hist) > 0:
                tb_wins = sum(1 for w in tb_hist if w)
                out[f"{prefix}_tiebreak_win_pct"].append(tb_wins / len(tb_hist))
            else:
                out[f"{prefix}_tiebreak_win_pct"].append(0.5)

            # Comeback rate
            cb_hist = comeback_history[pid]
            if len(cb_hist) > 0:
                out[f"{prefix}_comeback_rate"].append(np.mean(cb_hist))
            else:
                out[f"{prefix}_comeback_rate"].append(0.0)

            # Decisive set win %
            ds_hist = decisive_history[pid]
            if len(ds_hist) > 0:
                played = sum(1 for p, _ in ds_hist if p)
                won = sum(1 for p, w in ds_hist if p and w)
                out[f"{prefix}_decisive_set_win_pct"].append(
                    won / played if played > 0 else 0.5
                )
            else:
                out[f"{prefix}_decisive_set_win_pct"].append(0.5)

            # Dominance score (avg game margin in recent matches)
            dom_hist = dominance_history[pid]
            if len(dom_hist) > 0:
                out[f"{prefix}_dominance_score"].append(np.mean(dom_hist))
            else:
                out[f"{prefix}_dominance_score"].append(0.0)

            # Retirement rate (how often this player retired from a match)
            ret_hist = retirement_history[pid]
            if len(ret_hist) > 0:
                out[f"{prefix}_retirement_rate"].append(np.mean(ret_hist))
            else:
                out[f"{prefix}_retirement_rate"].append(0.0)

            # Elo slope (trend over recent matches)
            elo_hist = elo_history[pid]
            if len(elo_hist) >= 3:
                elos = list(elo_hist)
                # Simple linear slope: (last - first) / n_points
                out[f"{prefix}_elo_slope"].append(
                    (elos[-1] - elos[0]) / len(elos)
                )
            else:
                out[f"{prefix}_elo_slope"].append(0.0)

            # Rank momentum (lower = better, so negative = improving)
            rk_hist = rank_history[pid]
            if len(rk_hist) >= 2:
                ranks = list(rk_hist)
                # Negative means improving (rank number going down)
                out[f"{prefix}_rank_momentum"].append(
                    (ranks[0] - ranks[-1]) / len(ranks)
                )
            else:
                out[f"{prefix}_rank_momentum"].append(0.0)

            # Games in last 7 / 14 days (fatigue)
            g_hist = games_history[pid]
            cutoff_7 = date - pd.Timedelta(days=7)
            cutoff_14 = date - pd.Timedelta(days=14)
            games_7 = sum(g for d, g in g_hist if d >= cutoff_7)
            games_14 = sum(g for d, g in g_hist if d >= cutoff_14)
            out[f"{prefix}_games_last7d"].append(games_7)
            out[f"{prefix}_games_last14d"].append(games_14)

            # 3-set match percentage in last 10 matches
            ts_hist = three_set_history[pid]
            # Count recent matches (using games_history length as proxy)
            recent_matches = [(d, g) for d, g in g_hist[-10:]] if g_hist else []
            if len(recent_matches) > 0:
                recent_3set = sum(
                    1 for d, _ in recent_matches
                    if any(td == d for td in ts_hist[-20:])
                )
                out[f"{prefix}_three_set_pct_last10"].append(
                    recent_3set / len(recent_matches)
                )
            else:
                out[f"{prefix}_three_set_pct_last10"].append(0.0)

            # Venue win percentage
            v_rec = venue_record[tourney][pid]
            total_v = v_rec[0] + v_rec[1]
            if total_v > 0:
                out[f"{prefix}_venue_win_pct"].append(v_rec[0] / total_v)
            else:
                out[f"{prefix}_venue_win_pct"].append(0.5)

        # ---- Update accumulators with current match ----

        if parsed and not parsed["is_walkover"]:
            # Tiebreaks
            if parsed["tiebreaks"] > 0:
                for w_games, l_games in parsed["sets"]:
                    if (w_games == 7 and l_games == 6):
                        tiebreak_history[wid].append(True)
                        tiebreak_history[lid].append(False)
                    elif (w_games == 6 and l_games == 7):
                        tiebreak_history[wid].append(False)
                        tiebreak_history[lid].append(True)

            # Comeback (winner lost 1st set)
            comeback_history[wid].append(parsed["comeback"])
            comeback_history[lid].append(False)  # loser never "comes back"

            # Decisive set
            decisive_history[wid].append((parsed["decisive_set"],
                                          parsed["decisive_set"]))
            decisive_history[lid].append((parsed["decisive_set"], False))

            # Dominance: game margin (positive = dominant win, negative = close/lost)
            total_w = sum(w for w, l in parsed["sets"])
            total_l = sum(l for w, l in parsed["sets"])
            dominance_history[wid].append(total_w - total_l)
            dominance_history[lid].append(total_l - total_w)

            # Retirement: did the loser retire?
            retirement_history[lid].append(parsed["is_retirement"])
            retirement_history[wid].append(False)

            # Games for fatigue
            games_history[wid].append((date, parsed["total_games"]))
            games_history[lid].append((date, parsed["total_games"]))

            # 3-set tracking
            if parsed["n_sets"] >= 3:
                three_set_history[wid].append(date)
                three_set_history[lid].append(date)

        # Elo tracking
        w_elo = row.get("winner_elo", np.nan)
        l_elo = row.get("loser_elo", np.nan)
        if not pd.isna(w_elo):
            elo_history[wid].append(w_elo)
        if not pd.isna(l_elo):
            elo_history[lid].append(l_elo)

        # Rank tracking
        w_rank = row.get("winner_rank", np.nan)
        l_rank = row.get("loser_rank", np.nan)
        if not pd.isna(w_rank):
            rank_history[wid].append(w_rank)
        if not pd.isna(l_rank):
            rank_history[lid].append(l_rank)

        # Venue record update
        if not pd.isna(tourney) and tourney:
            venue_record[tourney][wid][0] += 1  # win
            venue_record[tourney][lid][1] += 1  # loss

    matches = matches.copy()
    for col, vals in out.items():
        matches[col] = vals

    return matches


# ---------------------------------------------------------------------------
# Feature column names for the model
# ---------------------------------------------------------------------------

ADVANCED_FEATURE_NAMES = [
    "tiebreak_win_pct", "comeback_rate", "decisive_set_win_pct",
    "dominance_score", "retirement_rate",
    "elo_slope", "rank_momentum",
    "games_last7d", "games_last14d", "three_set_pct_last10",
    "venue_win_pct",
]


def build_advanced_feature_cols(matches):
    """Build p1/p2 and diff columns from advanced features in the feature matrix.

    Must be called during build_feature_matrix, after compute_advanced_features.
    Returns list of new column names added.
    """
    rng = np.random.RandomState(42)
    swap = rng.randint(0, 2, size=len(matches)).astype(bool)

    new_cols = {}
    col_names = []

    for feat in ADVANCED_FEATURE_NAMES:
        w_vals = matches[f"winner_{feat}"].values.astype(float)
        l_vals = matches[f"loser_{feat}"].values.astype(float)

        p1 = np.where(swap, l_vals, w_vals)
        p2 = np.where(swap, w_vals, l_vals)
        diff = p1 - p2

        # Only add diff columns to keep feature count manageable
        col_name = f"{feat}_diff"
        new_cols[col_name] = diff
        col_names.append(col_name)

    return new_cols, col_names


# Diff column names for use by other modules
ADVANCED_DIFF_COLS = [f"{f}_diff" for f in ADVANCED_FEATURE_NAMES]
