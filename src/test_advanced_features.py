"""Test advanced features: score-based, trajectory, fatigue, venue."""

import sys
import os
import warnings

sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/anita/Documents/Tennis/src")

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from data_loader import load_matches
from features import (
    compute_elo, compute_rolling_win_pct, compute_head_to_head,
    compute_rolling_serve_stats, compute_momentum, build_feature_matrix,
)
from model import FEATURE_COLS
from advanced_features import (
    compute_advanced_features, build_advanced_feature_cols, ADVANCED_DIFF_COLS,
)

CACHE_DIR = "/home/anita/Documents/Tennis/data/cache"
FEAT_44 = list(FEATURE_COLS)


def score_model(y_true, model, X):
    pred = model.predict(X).astype(int)
    prob = model.predict_proba(X)[:, 1]
    return accuracy_score(y_true, pred), roc_auc_score(y_true, prob)


print("=" * 72)
print("ADVANCED FEATURES TEST")
print("=" * 72)

# Step 1: Load and compute base features (need raw match data for scores)
print("\n[1/4] Loading matches...")
matches = load_matches(end_year=2024)
print(f"  {len(matches):,} matches")

print("[2/4] Computing base features (ELO, serve, momentum)...")
matches = compute_elo(matches)
matches = compute_rolling_win_pct(matches)
matches = compute_head_to_head(matches)
matches = compute_rolling_serve_stats(matches)
matches = compute_momentum(matches)

print("[3/4] Computing advanced features (score, trajectory, fatigue, venue)...")
matches = compute_advanced_features(matches)

print("[4/4] Building feature matrix...")
fm = build_feature_matrix(matches)

# Add advanced diff columns
adv_cols_data, adv_col_names = build_advanced_feature_cols(matches)
for col, vals in adv_cols_data.items():
    fm[col] = vals

print(f"  Feature matrix: {fm.shape}")
print(f"  Advanced features: {adv_col_names}")

# Temporal split
mask = fm["tourney_date"] < pd.Timestamp("2024-01-01")
train = fm[mask]
test = fm[~mask]
y_train = train["target"]
y_test = test["target"]
print(f"  Train: {len(train):,}, Test: {len(test):,}")

# Also load odds for combined test
print("\nLoading odds features...")
fm_odds = pd.read_csv(f"{CACHE_DIR}/feature_matrix_with_odds.csv")
fm_odds["tourney_date"] = pd.to_datetime(fm_odds["tourney_date"])
from odds_integration import ODDS_FEATURE_COLS
# The odds matrix and our fm have the same row order (same matches, same seed)
# but were built from separate runs. Align by index.
for col in ODDS_FEATURE_COLS:
    fm[col] = fm_odds[col].values

# Refresh train/test after adding odds columns
mask = fm["tourney_date"] < pd.Timestamp("2024-01-01")
train = fm[mask]
test = fm[~mask]
y_train = train["target"]
y_test = test["target"]

# Feature sets
FEAT_ADV = FEAT_44 + ADVANCED_DIFF_COLS
FEAT_ADV_ODDS = FEAT_44 + ADVANCED_DIFF_COLS + ODDS_FEATURE_COLS

configs = [
    ("Baseline (44)", FEAT_44),
    ("+ Advanced (55)", FEAT_ADV),
    ("+ Advanced + Odds (61)", FEAT_ADV_ODDS),
]

# Run
print("\n" + "=" * 72)
print("RESULTS")
print("=" * 72)
print(f"\n{'Config':<40s} | {'Accuracy':>8s} | {'AUC':>7s} | {'vs Base':>10s}")
print("-" * 40 + "-+-" + "-" * 8 + "-+-" + "-" * 7 + "-+-" + "-" * 10)

baseline_acc = baseline_auc = None
for name, feats in configs:
    cb = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05,
        random_seed=42, verbose=0, thread_count=-1,
    )
    cb.fit(train[feats], y_train)
    acc, auc = score_model(y_test, cb, test[feats])

    if baseline_acc is None:
        baseline_acc, baseline_auc = acc, auc
        diff = "--"
    else:
        diff = f"{(acc - baseline_acc) * 100:+.2f}pp"

    print(f"{name:<40s} | {acc * 100:>7.2f}% | {auc:>.4f} | {diff:>10s}")

    if name == "+ Advanced (55)":
        # Show feature importance
        importances = cb.get_feature_importance()
        feat_imp = pd.Series(importances, index=feats).sort_values(ascending=False)
        print(f"\n  Advanced feature ranks:")
        ranks = {f: i + 1 for i, (f, _) in enumerate(feat_imp.items())}
        for col in ADVANCED_DIFF_COLS:
            r = ranks.get(col, "?")
            imp = feat_imp.get(col, 0)
            print(f"    rank {r:>3}: {col:35s} (imp={imp:.2f})")
        print()

# Save augmented feature matrix for combining with rally/MCP later
out_path = f"{CACHE_DIR}/feature_matrix_with_advanced.csv"
fm.to_csv(out_path, index=False)
print(f"\nSaved to {out_path}")
print("DONE.")
