"""Cache feature matrix to disk to avoid repeated computation."""

import sys
import os
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)  # line buffering

sys.path.insert(0, "/home/anita/Documents/Tennis/src")

from data_loader import load_matches
from features import (
    compute_elo,
    compute_rolling_win_pct,
    compute_head_to_head,
    compute_rolling_serve_stats,
    compute_momentum,
    build_feature_matrix,
)
from advanced_features import compute_advanced_features
from ibm_features import compute_ibm_features

print("Loading matches...")
matches = load_matches(end_year=2026)
print(f"Loaded {len(matches):,} matches")

print("Computing ELO...")
matches = compute_elo(matches)
print("Computing rolling win percentages...")
matches = compute_rolling_win_pct(matches)
print("Computing head-to-head...")
matches = compute_head_to_head(matches)
print("Computing rolling serve stats...")
matches = compute_rolling_serve_stats(matches)
print("Computing momentum features...")
matches = compute_momentum(matches)
print("Computing advanced features...")
matches = compute_advanced_features(matches)
print("Computing IBM-inspired features...")
matches = compute_ibm_features(matches)
print("Building feature matrix...")
fm = build_feature_matrix(matches)

print(f"Feature matrix: {fm.shape}")

# Save both to parquet
out_dir = "/home/anita/Documents/Tennis/data/cache"
import os
os.makedirs(out_dir, exist_ok=True)

fm.to_csv(f"{out_dir}/feature_matrix.csv", index=False)
print(f"Saved feature matrix to {out_dir}/feature_matrix.csv")

# Also save the matches df (need it for surface MCP)
# Only keep columns needed for surface MCP features
keep_cols = ["winner_name", "loser_name", "surface", "tourney_date"]
matches[keep_cols].to_csv(f"{out_dir}/matches_slim.csv", index=False)
print(f"Saved slim matches to {out_dir}/matches_slim.csv")
print("DONE")
