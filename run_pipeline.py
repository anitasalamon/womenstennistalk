"""WTA Tennis Match Prediction Pipeline.

End-to-end pipeline: load data → engineer features → train CatBoost → evaluate.
Uses strict temporal splitting to avoid data leakage.
"""

import sys
sys.path.insert(0, ".")

from src.data_loader import load_matches
from src.features import (
    compute_elo,
    compute_rolling_win_pct,
    compute_head_to_head,
    compute_rolling_serve_stats,
    compute_momentum,
    build_feature_matrix,
)
from src.advanced_features import compute_advanced_features
from src.ibm_features import compute_ibm_features
from src.model import temporal_train_test_split, train_model, evaluate_model, plot_feature_importance, plot_yearly_accuracy

print("=" * 60)
print("WTA Tennis Match Prediction")
print("=" * 60)

# Step 1: Load data
print("\n[1/9] Loading match data (1985-2026)...")
matches = load_matches(start_year=1985, end_year=2026)
print(f"  Loaded {len(matches):,} matches")
print(f"  Date range: {matches['tourney_date'].min().date()} to {matches['tourney_date'].max().date()}")
print(f"  Surfaces: {matches['surface'].value_counts().to_dict()}")

# Step 2: Compute ELO ratings
print("\n[2/9] Computing ELO ratings (overall + surface-specific)...")
matches = compute_elo(matches)
print(f"  ELO diff range: [{matches['elo_diff'].min():.0f}, {matches['elo_diff'].max():.0f}]")

# Step 3: Rolling win percentages
print("\n[3/9] Computing rolling win percentages...")
matches = compute_rolling_win_pct(matches, windows=(10, 25, 50))

# Step 4: Head-to-head
print("\n[4/9] Computing head-to-head records...")
matches = compute_head_to_head(matches)

# Step 5: Rolling serve/return statistics
print("\n[5/9] Computing rolling serve/return statistics...")
matches = compute_rolling_serve_stats(matches)

# Step 6: Momentum features
print("\n[6/9] Computing momentum features...")
matches = compute_momentum(matches)

# Step 7: Advanced features (score-based, trajectory, fatigue, venue)
print("\n[7/9] Computing advanced features...")
matches = compute_advanced_features(matches)

# Step 8: IBM-inspired features (pseudo-odds, surface h2h, tournament momentum)
print("\n[8/9] Computing IBM-inspired features...")
matches = compute_ibm_features(matches)

# Step 9: Build feature matrix and train
print("\n[9/9] Building feature matrix...")
df = build_feature_matrix(matches)
print(f"  Feature matrix: {df.shape[0]:,} rows × {df.shape[1]} columns")

# Temporal split: train on everything before 2025, test on 2025-2026
train, test = temporal_train_test_split(df, test_start_date="2025-01-01")
print(f"\n  Train: {len(train):,} matches (before 2025)")
print(f"  Test:  {len(test):,} matches (2025-2026)")

print("\n" + "=" * 60)
print("Training CatBoost...")
print("=" * 60)
model = train_model(train)

print("\n" + "=" * 60)
print("Evaluation (2025-2026 holdout)")
print("=" * 60 + "\n")
results = evaluate_model(model, test)

# Save plots
fig1 = plot_feature_importance(model)
fig1.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
print("\nSaved: feature_importance.png")

fig2 = plot_yearly_accuracy(model, test)
fig2.savefig("yearly_accuracy.png", dpi=150, bbox_inches="tight")
print("Saved: yearly_accuracy.png")

print("\nDone!")
