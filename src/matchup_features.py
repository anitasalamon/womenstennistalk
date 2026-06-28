"""Matchup interaction features for WTA match prediction.

Instead of simple player-metric diffs (A - B), these features capture HOW
player styles interact. For example, an aggressive player facing a weak
defender should get a boost beyond what the raw diff shows.

Each interaction is computed in both directions (p1 attacking p2 AND p2
attacking p1) plus the diff, yielding 3 columns per interaction.
"""

import numpy as np
import pandas as pd

# Interaction definitions: (name, p1_metric, p2_metric, formula)
# Each formula takes (p1_val, p2_val) and returns a scalar.
INTERACTIONS = [
    {
        "name": "attack_vs_defense",
        "desc": "p1 winner_rate * (1 - p2 winner_rate)",
        "p1_metric": "winner_rate",
        "p2_metric": "winner_rate",
        "formula": lambda p1, p2: p1 * (1.0 - p2),
    },
    {
        "name": "fh_attack_vs_bh_weakness",
        "desc": "p1 fh_winner_pct * p2 fh_ue_pct (hit to BH side)",
        "p1_metric": "fh_winner_pct",
        "p2_metric": "fh_ue_pct",
        "formula": lambda p1, p2: p1 * p2,
    },
    {
        "name": "net_vs_counter",
        "desc": "p1 net_approach_rate * (1 - p2 net_win_rate)",
        "p1_metric": "net_approach_rate",
        "p2_metric": "net_win_rate",
        "formula": lambda p1, p2: p1 * (1.0 - p2),
    },
    {
        "name": "serve_dominance",
        "desc": "p1 first_serve_win_pct * (1 - p2 return_win_rate)",
        "p1_metric": "first_serve_win_pct",
        "p2_metric": "return_win_rate",
        "formula": lambda p1, p2: p1 * (1.0 - p2),
    },
    {
        "name": "rally_dominance_interaction",
        "desc": "p1 rally_dominance * (1 - p2 rally_dominance)",
        "p1_metric": "rally_dominance",
        "p2_metric": "rally_dominance",
        "formula": lambda p1, p2: p1 * (1.0 - p2),
    },
]

# Feature column names produced by build_matchup_features
MATCHUP_FEATURE_COLS = []
for ix in INTERACTIONS:
    name = ix["name"]
    MATCHUP_FEATURE_COLS.extend([
        f"p1_{name}",
        f"p2_{name}",
        f"{name}_diff",
    ])


def build_matchup_features(matches, profiles_df, swap):
    """Build matchup interaction features for each match.

    Args:
        matches: Original matches DataFrame (with winner_name, loser_name columns).
        profiles_df: Player profiles DataFrame from build_player_profiles(),
                     indexed by player name with style metric columns.
        swap: Boolean array (same length as matches) indicating whether
              winner/loser are swapped to p1/p2. True means p1=loser, p2=winner.

    Returns:
        DataFrame with interaction feature columns, aligned to matches index.
        NaN values (players not in MCP profiles) are filled with 0.
    """
    winner_names = matches["winner_name"].values
    loser_names = matches["loser_name"].values

    # p1/p2 assignment (same logic as build_feature_matrix)
    p1_names = np.where(swap, loser_names, winner_names)
    p2_names = np.where(swap, winner_names, loser_names)

    n = len(matches)
    profile_index = set(profiles_df.index)

    result = pd.DataFrame(index=range(n))

    for ix in INTERACTIONS:
        name = ix["name"]
        p1_metric = ix["p1_metric"]
        p2_metric = ix["p2_metric"]
        formula = ix["formula"]

        # Look up metric values for each player
        p1_attack_vals = np.full(n, np.nan)  # p1's attacking metric
        p1_defend_vals = np.full(n, np.nan)  # p1's defending metric (used when p2 attacks)
        p2_attack_vals = np.full(n, np.nan)  # p2's attacking metric
        p2_defend_vals = np.full(n, np.nan)  # p2's defending metric (used when p1 attacks)

        for i in range(n):
            p1_name = p1_names[i]
            p2_name = p2_names[i]

            if p1_name in profile_index:
                p1_attack_vals[i] = profiles_df.loc[p1_name, p1_metric]
                p1_defend_vals[i] = profiles_df.loc[p1_name, p2_metric]
            if p2_name in profile_index:
                p2_attack_vals[i] = profiles_df.loc[p2_name, p1_metric]
                p2_defend_vals[i] = profiles_df.loc[p2_name, p2_metric]

        # Compute interaction in both directions
        # p1 attacking p2: formula(p1_attack, p2_defend)
        p1_interaction = np.array([
            formula(p1_attack_vals[i], p2_defend_vals[i])
            if not (np.isnan(p1_attack_vals[i]) or np.isnan(p2_defend_vals[i]))
            else np.nan
            for i in range(n)
        ])

        # p2 attacking p1: formula(p2_attack, p1_defend)
        p2_interaction = np.array([
            formula(p2_attack_vals[i], p1_defend_vals[i])
            if not (np.isnan(p2_attack_vals[i]) or np.isnan(p1_defend_vals[i]))
            else np.nan
            for i in range(n)
        ])

        result[f"p1_{name}"] = p1_interaction
        result[f"p2_{name}"] = p2_interaction
        result[f"{name}_diff"] = p1_interaction - p2_interaction

    # Fill NaN with 0 (players not in MCP data)
    result = result.fillna(0.0)

    return result
