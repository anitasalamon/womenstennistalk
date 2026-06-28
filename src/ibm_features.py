"""IBM-inspired features: pseudo-odds, temporal weighting, surface h2h, indoor/outdoor.

These features address specific gaps identified after exhaustive experimentation:
1. Pseudo-odds from Elo — 100% coverage implied probability (vs 4.8% real odds)
2. Surface-specific head-to-head — h2h on clay is different from h2h on hard
3. Indoor/outdoor — known indoor tournaments mapped from tournament names
4. In-tournament momentum — quality of wins so far this week
5. Seeding interaction — seeded vs unseeded, seed differential
"""

import numpy as np
import pandas as pd
from collections import defaultdict


# ---------------------------------------------------------------------------
# Indoor tournament mapping (WTA tournaments known to be indoor)
# ---------------------------------------------------------------------------

# Key indoor WTA tournaments (historical + current)
INDOOR_TOURNAMENTS = {
    # Current indoor events
    "Linz", "Luxembourg", "Moscow", "Ostrava", "Cluj-Napoca", "Lyon",
    "Stuttgart", "WTA Finals", "Riyadh Finals", "St. Petersburg",
    "Shenzhen", "Zhuhai", "Singapore", "Tokyo", "Osaka",
    "Quebec City", "Kremlin Cup", "Zurich", "Doha", "Dubai",
    # Historical indoor events
    "Filderstadt", "Porsche Grand Prix", "Generali Ladies",
    "Pattaya", "Katowice", "Antwerp", "Sofia",
}

# Some tournaments are indoor hard but surface says "Hard" — we flag them
def _is_indoor(tourney_name):
    """Check if a tournament is typically played indoors."""
    if pd.isna(tourney_name):
        return 0
    for indoor in INDOOR_TOURNAMENTS:
        if indoor.lower() in str(tourney_name).lower():
            return 1
    return 0


# ---------------------------------------------------------------------------
# Compute all IBM-inspired features in a single chronological pass
# ---------------------------------------------------------------------------

def compute_ibm_features(matches):
    """Compute pseudo-odds, surface h2h, indoor flag, in-tournament momentum, seeding.

    All features use only past data (no leakage). Must be called AFTER compute_elo.
    """
    # Accumulators
    surface_h2h = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    # surface_h2h[surface][player_a][player_b] = wins for a vs b on this surface

    tourney_progress = {}
    # tourney_progress[(tourney_id, player_id)] = {games_won, games_lost, matches_won, opp_elo_sum}

    # Output arrays
    w_elo_prob, l_elo_prob = [], []  # pseudo-odds from Elo
    w_surf_h2h, l_surf_h2h = [], []  # surface-specific h2h
    indoor_flag = []  # 0/1
    w_tourney_games_won, l_tourney_games_won = [], []
    w_tourney_games_lost, l_tourney_games_lost = [], []
    w_tourney_opp_quality, l_tourney_opp_quality = [], []
    seed_diff = []  # winner_seed - loser_seed (lower = better)

    for _, row in matches.iterrows():
        wid = row["winner_id"]
        lid = row["loser_id"]
        surf = row.get("surface", "Hard")
        if pd.isna(surf):
            surf = "Hard"
        tourney_id = row.get("tourney_id", "")
        tourney_name = row.get("tourney_name", "")

        # --- 1. Pseudo-odds from Elo ---
        w_elo = row.get("winner_elo", 1500)
        l_elo = row.get("loser_elo", 1500)
        if pd.isna(w_elo):
            w_elo = 1500
        if pd.isna(l_elo):
            l_elo = 1500
        # Standard Elo expected score
        exp_w = 1.0 / (1.0 + 10 ** ((l_elo - w_elo) / 400))
        w_elo_prob.append(exp_w)
        l_elo_prob.append(1.0 - exp_w)

        # --- 2. Surface-specific head-to-head ---
        w_vs_l_on_surf = surface_h2h[surf][wid][lid]
        l_vs_w_on_surf = surface_h2h[surf][lid][wid]
        w_surf_h2h.append(w_vs_l_on_surf)
        l_surf_h2h.append(l_vs_w_on_surf)

        # --- 3. Indoor/outdoor ---
        indoor_flag.append(_is_indoor(tourney_name))

        # --- 4. In-tournament momentum ---
        w_key = (tourney_id, wid)
        l_key = (tourney_id, lid)

        w_prog = tourney_progress.get(w_key, {"gw": 0, "gl": 0, "mw": 0, "opp_elo": 0})
        l_prog = tourney_progress.get(l_key, {"gw": 0, "gl": 0, "mw": 0, "opp_elo": 0})

        w_tourney_games_won.append(w_prog["gw"])
        w_tourney_games_lost.append(w_prog["gl"])
        l_tourney_games_won.append(l_prog["gw"])
        l_tourney_games_lost.append(l_prog["gl"])

        # Avg opponent Elo faced so far in this tournament
        w_avg_opp = w_prog["opp_elo"] / w_prog["mw"] if w_prog["mw"] > 0 else 0
        l_avg_opp = l_prog["opp_elo"] / l_prog["mw"] if l_prog["mw"] > 0 else 0
        w_tourney_opp_quality.append(w_avg_opp)
        l_tourney_opp_quality.append(l_avg_opp)

        # --- 5. Seed differential ---
        w_seed = row.get("winner_seed", np.nan)
        l_seed = row.get("loser_seed", np.nan)
        # Lower seed number = better. Unseeded = effectively high number.
        try:
            w_s = float(w_seed) if not pd.isna(w_seed) else 33.0
        except (ValueError, TypeError):
            w_s = 33.0
        try:
            l_s = float(l_seed) if not pd.isna(l_seed) else 33.0
        except (ValueError, TypeError):
            l_s = 33.0
        seed_diff.append(l_s - w_s)  # positive = winner is better seeded

        # --- Update accumulators ---
        surface_h2h[surf][wid][lid] += 1

        # Parse score for in-tournament tracking
        score = row.get("score", "")
        import re
        if not pd.isna(score):
            sets = re.findall(r"(\d+)-(\d+)", str(score))
            gw = sum(int(w) for w, l in sets)
            gl = sum(int(l) for w, l in sets)
        else:
            gw, gl = 0, 0

        # Update tournament progress for both players
        if tourney_id:
            if w_key not in tourney_progress:
                tourney_progress[w_key] = {"gw": 0, "gl": 0, "mw": 0, "opp_elo": 0}
            tourney_progress[w_key]["gw"] += gw
            tourney_progress[w_key]["gl"] += gl
            tourney_progress[w_key]["mw"] += 1
            tourney_progress[w_key]["opp_elo"] += l_elo

            if l_key not in tourney_progress:
                tourney_progress[l_key] = {"gw": 0, "gl": 0, "mw": 0, "opp_elo": 0}
            tourney_progress[l_key]["gw"] += gl  # loser's games won = winner's games lost
            tourney_progress[l_key]["gl"] += gw
            tourney_progress[l_key]["mw"] += 1
            tourney_progress[l_key]["opp_elo"] += w_elo

    matches = matches.copy()
    matches["winner_elo_prob"] = w_elo_prob
    matches["loser_elo_prob"] = l_elo_prob
    matches["winner_surface_h2h"] = w_surf_h2h
    matches["loser_surface_h2h"] = l_surf_h2h
    matches["is_indoor"] = indoor_flag
    matches["winner_tourney_games_won"] = w_tourney_games_won
    matches["winner_tourney_games_lost"] = w_tourney_games_lost
    matches["loser_tourney_games_won"] = l_tourney_games_won
    matches["loser_tourney_games_lost"] = l_tourney_games_lost
    matches["winner_tourney_opp_quality"] = w_tourney_opp_quality
    matches["loser_tourney_opp_quality"] = l_tourney_opp_quality
    matches["seed_diff"] = seed_diff

    return matches


# ---------------------------------------------------------------------------
# Feature names for model
# ---------------------------------------------------------------------------

IBM_FEATURE_NAMES = [
    "elo_prob",          # pseudo-odds from Elo (100% coverage)
    "surface_h2h",       # surface-specific head-to-head
    "tourney_dominance",  # (games_won - games_lost) so far this tournament
    "tourney_opp_quality",  # avg Elo of opponents beaten this week
    "seed",              # seed differential
]

IBM_DIFF_COLS = [
    "elo_prob_diff",
    "surface_h2h_diff",
    "is_indoor",
    "tourney_dominance_diff",
    "tourney_opp_quality_diff",
    "seed_diff",
]


def build_ibm_feature_cols(matches):
    """Build p1/p2 and diff columns from IBM features.

    Must be called during build_feature_matrix, after compute_ibm_features.
    Returns dict of {col_name: values_array} and list of column names.
    """
    import numpy as np

    rng = np.random.RandomState(42)
    swap = rng.randint(0, 2, size=len(matches)).astype(bool)

    new_cols = {}

    # Elo probability diff
    w = matches["winner_elo_prob"].values.astype(float)
    l = matches["loser_elo_prob"].values.astype(float)
    p1 = np.where(swap, l, w)
    p2 = np.where(swap, w, l)
    new_cols["elo_prob_diff"] = p1 - p2

    # Surface h2h diff
    w = matches["winner_surface_h2h"].values.astype(float)
    l = matches["loser_surface_h2h"].values.astype(float)
    p1 = np.where(swap, l, w)
    p2 = np.where(swap, w, l)
    new_cols["surface_h2h_diff"] = p1 - p2

    # Indoor flag (not player-specific, no swap needed)
    new_cols["is_indoor"] = matches["is_indoor"].values.astype(float)

    # Tournament dominance diff (games won - games lost so far)
    w_dom = (matches["winner_tourney_games_won"] - matches["winner_tourney_games_lost"]).values.astype(float)
    l_dom = (matches["loser_tourney_games_won"] - matches["loser_tourney_games_lost"]).values.astype(float)
    p1 = np.where(swap, l_dom, w_dom)
    p2 = np.where(swap, w_dom, l_dom)
    new_cols["tourney_dominance_diff"] = p1 - p2

    # Tournament opponent quality diff
    w = matches["winner_tourney_opp_quality"].values.astype(float)
    l = matches["loser_tourney_opp_quality"].values.astype(float)
    p1 = np.where(swap, l, w)
    p2 = np.where(swap, w, l)
    new_cols["tourney_opp_quality_diff"] = p1 - p2

    # Seed diff
    sd = matches["seed_diff"].values.astype(float)
    new_cols["seed_diff"] = np.where(swap, -sd, sd)

    return new_cols, IBM_DIFF_COLS
