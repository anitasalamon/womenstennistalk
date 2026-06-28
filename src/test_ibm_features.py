"""Test IBM-inspired features + temporal weighting."""

import sys, os, warnings
sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/anita/Documents/Tennis/src")

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from data_loader import load_matches
from features import (compute_elo, compute_rolling_win_pct, compute_head_to_head,
                       compute_rolling_serve_stats, compute_momentum, build_feature_matrix)
from advanced_features import compute_advanced_features
from ibm_features import compute_ibm_features, build_ibm_feature_cols, IBM_DIFF_COLS
from model import FEATURE_COLS

FEAT_55 = list(FEATURE_COLS)

print("=" * 72)
print("IBM FEATURES + TEMPORAL WEIGHTING TEST")
print("=" * 72)

# Full pipeline
print("\n[1/6] Loading matches...")
matches = load_matches(end_year=2024)
print(f"  {len(matches):,} matches")

print("[2/6] Computing ELO...")
matches = compute_elo(matches)
print("[3/6] Computing rolling/h2h/serve/momentum...")
matches = compute_rolling_win_pct(matches)
matches = compute_head_to_head(matches)
matches = compute_rolling_serve_stats(matches)
matches = compute_momentum(matches)
print("[4/6] Computing advanced features...")
matches = compute_advanced_features(matches)
print("[5/6] Computing IBM features...")
matches = compute_ibm_features(matches)

print("[6/6] Building feature matrix...")
fm = build_feature_matrix(matches)

# Add IBM feature columns
ibm_cols, ibm_names = build_ibm_feature_cols(matches)
for col, vals in ibm_cols.items():
    fm[col] = vals

FEAT_61 = FEAT_55 + IBM_DIFF_COLS

# Also add odds
from odds_integration import ODDS_FEATURE_COLS
CACHE = "/home/anita/Documents/Tennis/data/cache"
fm_odds = pd.read_csv(f"{CACHE}/feature_matrix_with_odds.csv")
for col in ODDS_FEATURE_COLS:
    fm[col] = fm_odds[col].values

FEAT_67 = FEAT_61 + ODDS_FEATURE_COLS

# Temporal split
mask = fm["tourney_date"] < pd.Timestamp("2024-01-01")
train = fm[mask]; test = fm[~mask]
y_train = train["target"]; y_test = test["target"]

print(f"\nTrain: {len(train):,}, Test: {len(test):,}")
print(f"IBM feature columns: {IBM_DIFF_COLS}")

# Temporal sample weights: exponential decay
# More recent matches get higher weight
train_years = pd.to_datetime(train["tourney_date"]).dt.year
max_year = train_years.max()
# decay: weight = exp(-lambda * (max_year - year))
# lambda=0.05 means 2023 has weight 1.0, 2013 has ~0.61, 1993 has ~0.22
decay_lambda = 0.05
sample_weights = np.exp(-decay_lambda * (max_year - train_years))


def train_eval(train_df, test_df, feats, weights=None, label=""):
    cb = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05,
                            random_seed=42, verbose=0, thread_count=-1)
    if weights is not None:
        cb.fit(train_df[feats], train_df["target"], sample_weight=weights)
    else:
        cb.fit(train_df[feats], train_df["target"])
    pred = cb.predict(test_df[feats]).astype(int)
    prob = cb.predict_proba(test_df[feats])[:, 1]
    return accuracy_score(test_df["target"], pred), roc_auc_score(test_df["target"], prob), cb


# Run all configurations
configs = [
    ("Baseline (55 feat)",                    FEAT_55, None),
    ("+ IBM features (61 feat)",              FEAT_61, None),
    ("+ IBM + temporal weighting (61 feat)",  FEAT_61, sample_weights),
    ("+ IBM + odds (67 feat)",                FEAT_67, None),
    ("+ IBM + odds + temporal (67 feat)",     FEAT_67, sample_weights),
    ("Previous best: 55 + odds (61 feat)",    FEAT_55 + ODDS_FEATURE_COLS, None),
]

print("\n" + "=" * 72)
print("RESULTS")
print("=" * 72)
print(f"\n{'Config':<48s} | {'Acc':>7s} | {'AUC':>7s} | {'vs Base':>8s}")
print("-" * 48 + "-+-" + "-" * 7 + "-+-" + "-" * 7 + "-+-" + "-" * 8)

bl_acc = bl_auc = None
best_auc = 0
best_model = None
best_name = None
best_feats = None

for name, feats, weights in configs:
    acc, auc, cb = train_eval(train, test, feats, weights)
    if bl_acc is None:
        bl_acc, bl_auc = acc, auc
        d = "--"
    else:
        d = f"{(acc-bl_acc)*100:+.2f}pp"
    print(f"{name:<48s} | {acc*100:>6.2f}% | {auc:>.4f} | {d:>8s}")
    if auc > best_auc:
        best_auc = auc
        best_model = cb
        best_name = name
        best_feats = feats

print(f"\nBest: {best_name} (AUC={best_auc:.4f})")

# Feature importance for best model
importances = best_model.get_feature_importance()
feat_imp = pd.Series(importances, index=best_feats).sort_values(ascending=False)
print(f"\n--- Top 25 features ---")
for i, (f, imp) in enumerate(feat_imp.head(25).items()):
    tag = " [IBM]" if f in IBM_DIFF_COLS else ""
    tag = " [odds]" if f in ODDS_FEATURE_COLS else tag
    print(f"  {i+1:>2}. {f:40s}: {imp:>5.2f}{tag}")

print(f"\n--- IBM feature ranks ---")
ranks = {f: i+1 for i, (f, _) in enumerate(feat_imp.items())}
for f in IBM_DIFF_COLS:
    print(f"  rank {ranks.get(f, '?'):>3}: {f:35s} (imp={feat_imp.get(f, 0):.2f})")

print("\nDONE.")
