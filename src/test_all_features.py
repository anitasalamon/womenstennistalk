"""Test all feature combinations: rally + net + return depth + odds."""

import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/anita/Documents/Tennis/src")

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from model import FEATURE_COLS
from rally_features import build_rally_profiles, add_rally_features, RALLY_DIFF_COLS
from mcp_extended_features import (
    build_net_profiles, build_return_depth_profiles,
    add_extended_mcp_features, ALL_EXTENDED_DIFF_COLS,
)
from odds_integration import ODDS_FEATURE_COLS

CACHE_DIR = "/home/anita/Documents/Tennis/data/cache"
FEAT_44 = list(FEATURE_COLS)


def score(y_true, model, X):
    pred = model.predict(X).astype(int)
    prob = model.predict_proba(X)[:, 1]
    return accuracy_score(y_true, pred), roc_auc_score(y_true, prob)


def train_eval(train, test, feat_cols, label=""):
    cb = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05,
        random_seed=42, verbose=0, thread_count=-1,
    )
    cb.fit(train[feat_cols], train["target"])
    acc, auc = score(test["target"], cb, test[feat_cols])
    return acc, auc, cb


print("=" * 72)
print("COMPREHENSIVE FEATURE TEST")
print("=" * 72)

# Load base data
print("\nLoading data...")
fm = pd.read_csv(f"{CACHE_DIR}/feature_matrix.csv")
fm["tourney_date"] = pd.to_datetime(fm["tourney_date"])
ms = pd.read_csv(f"{CACHE_DIR}/matches_slim.csv")
ms["tourney_date"] = pd.to_datetime(ms["tourney_date"])

# Build all MCP profiles (cutoff 2024)
print("\nBuilding MCP profiles (cutoff 2024)...")
rally_surf, rally_overall = build_rally_profiles(cutoff_date="20240101")
net_surf, net_overall = build_net_profiles(cutoff_date="20240101")
rd_surf, rd_overall = build_return_depth_profiles(cutoff_date="20240101")

# Add all MCP features
print("\nAdding rally features...")
fm_all = add_rally_features(fm, ms, rally_surf, rally_overall)
print("\nAdding net + return depth features...")
fm_all = add_extended_mcp_features(fm_all, ms, net_surf, net_overall, rd_surf, rd_overall)

# Fill NaN with 0 for all MCP features
mcp_cols = RALLY_DIFF_COLS + ALL_EXTENDED_DIFF_COLS
fm_all[mcp_cols] = fm_all[mcp_cols].fillna(0)

# Load odds
print("\nAdding odds features...")
fm_odds = pd.read_csv(f"{CACHE_DIR}/feature_matrix_with_odds.csv")
fm_odds["tourney_date"] = pd.to_datetime(fm_odds["tourney_date"])
for col in ODDS_FEATURE_COLS:
    fm_all[col] = fm_odds[col].values

# Temporal split
mask = fm_all["tourney_date"] < pd.Timestamp("2024-01-01")
train = fm_all[mask]
test = fm_all[~mask]

print(f"\nTrain: {len(train):,}, Test: {len(test):,}")

# Define feature sets
feature_sets = {
    "Baseline (44)": FEAT_44,
    "+ Rally (56)": FEAT_44 + RALLY_DIFF_COLS,
    "+ Net+RetDepth (50)": FEAT_44 + ALL_EXTENDED_DIFF_COLS,
    "+ All MCP (62)": FEAT_44 + mcp_cols,
    "+ Odds (50)": FEAT_44 + ODDS_FEATURE_COLS,
    "+ Rally + Odds (62)": FEAT_44 + RALLY_DIFF_COLS + ODDS_FEATURE_COLS,
    "+ All MCP + Odds (68)": FEAT_44 + mcp_cols + ODDS_FEATURE_COLS,
}

# Run all
print("\n" + "=" * 72)
print("RESULTS")
print("=" * 72)
print(f"\n{'Configuration':<40s} | {'Accuracy':>8s} | {'AUC':>7s} | {'vs Baseline':>12s}")
print("-" * 40 + "-+-" + "-" * 8 + "-+-" + "-" * 7 + "-+-" + "-" * 12)

baseline_acc = None
best_model = None
best_name = None
best_auc = 0

for name, feat_cols in feature_sets.items():
    acc, auc, model = train_eval(train, test, feat_cols)
    if baseline_acc is None:
        baseline_acc = acc
        baseline_auc = auc
        diff_str = "--"
    else:
        diff_str = f"{(acc - baseline_acc) * 100:+.2f}pp"
    print(f"{name:<40s} | {acc * 100:>7.2f}% | {auc:>.4f} | {diff_str:>12s}")

    if auc > best_auc:
        best_auc = auc
        best_model = model
        best_name = name

print(f"\nBest by AUC: {best_name} (AUC={best_auc:.4f})")

# Feature importance for best model
if best_model and best_name:
    best_feats = feature_sets[best_name]
    importances = best_model.get_feature_importance()
    feat_imp = pd.Series(importances, index=best_feats).sort_values(ascending=False)

    print(f"\n--- Top 25 features ({best_name}) ---")
    for i, (feat, imp) in enumerate(feat_imp.head(25).items()):
        tag = ""
        if feat in RALLY_DIFF_COLS:
            tag = " [rally]"
        elif feat in ALL_EXTENDED_DIFF_COLS:
            tag = " [net/ret]"
        elif feat in ODDS_FEATURE_COLS:
            tag = " [odds]"
        print(f"  {i+1:>2}. {feat:40s}: {imp:>5.2f}{tag}")

    # Where do new features rank?
    new_feats = [f for f in best_feats if f not in FEAT_44]
    if new_feats:
        print(f"\n--- New feature rankings ---")
        ranks = {f: i + 1 for i, (f, _) in enumerate(feat_imp.items())}
        for f in sorted(new_feats, key=lambda x: ranks.get(x, 999)):
            print(f"  rank {ranks[f]:>3}: {f:40s} (imp={feat_imp[f]:.2f})")

print("\nDONE.")
