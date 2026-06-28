"""Test impact of rally profile features on CatBoost accuracy."""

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

CACHE_DIR = "/home/anita/Documents/Tennis/data/cache"

print("=" * 72)
print("RALLY FEATURE IMPACT TEST")
print("=" * 72)

# Load cached data
fm = pd.read_csv(f"{CACHE_DIR}/feature_matrix.csv")
fm["tourney_date"] = pd.to_datetime(fm["tourney_date"])
matches_slim = pd.read_csv(f"{CACHE_DIR}/matches_slim.csv")
matches_slim["tourney_date"] = pd.to_datetime(matches_slim["tourney_date"])

# Build rally profiles (cutoff at 2024 to avoid leakage)
print("\nBuilding rally profiles (cutoff 2024-01-01)...")
surf_prof, overall_prof = build_rally_profiles(cutoff_date="20240101")

# Add features
print("\nAdding rally features to feature matrix...")
fm_rally = add_rally_features(fm, matches_slim, surf_prof, overall_prof)
fm_rally[RALLY_DIFF_COLS] = fm_rally[RALLY_DIFF_COLS].fillna(0)

# Temporal split
mask = fm_rally["tourney_date"] < pd.Timestamp("2024-01-01")
train = fm_rally[mask]
test = fm_rally[~mask]
y_train = train["target"]
y_test = test["target"]

FEAT_44 = list(FEATURE_COLS)
FEAT_RALLY = FEAT_44 + RALLY_DIFF_COLS

print(f"\nTrain: {len(train):,}, Test: {len(test):,}")
print(f"Base features: {len(FEAT_44)}, With rally: {len(FEAT_RALLY)}")
print(f"Rally feature columns: {RALLY_DIFF_COLS}")

# Baseline
print("\n--- CatBoost baseline (44 features) ---")
cb = CatBoostClassifier(
    iterations=500, depth=6, learning_rate=0.05, random_seed=42,
    verbose=0, thread_count=-1,
)
cb.fit(train[FEAT_44], y_train)
pred = cb.predict(test[FEAT_44]).astype(int)
prob = cb.predict_proba(test[FEAT_44])[:, 1]
acc = accuracy_score(y_test, pred)
auc = roc_auc_score(y_test, prob)
print(f"Acc={acc:.4f}, AUC={auc:.4f}")

# With rally features
print(f"\n--- CatBoost + rally ({len(FEAT_RALLY)} features) ---")
cb2 = CatBoostClassifier(
    iterations=500, depth=6, learning_rate=0.05, random_seed=42,
    verbose=0, thread_count=-1,
)
cb2.fit(train[FEAT_RALLY], y_train)
pred2 = cb2.predict(test[FEAT_RALLY]).astype(int)
prob2 = cb2.predict_proba(test[FEAT_RALLY])[:, 1]
acc2 = accuracy_score(y_test, pred2)
auc2 = roc_auc_score(y_test, prob2)
print(f"Acc={acc2:.4f}, AUC={auc2:.4f}")
print(f"  vs baseline: {(acc2-acc)*100:+.2f} pp accuracy, {(auc2-auc):+.4f} AUC")

# Combined: rally + odds
print("\n--- CatBoost + rally + odds ---")
try:
    fm_odds = pd.read_csv(f"{CACHE_DIR}/feature_matrix_with_odds.csv")
    fm_odds["tourney_date"] = pd.to_datetime(fm_odds["tourney_date"])
    from odds_integration import ODDS_FEATURE_COLS

    # Add rally features to the odds-augmented matrix
    fm_combined = add_rally_features(fm_odds, matches_slim, surf_prof, overall_prof)
    fm_combined[RALLY_DIFF_COLS] = fm_combined[RALLY_DIFF_COLS].fillna(0)

    FEAT_ALL = FEAT_44 + RALLY_DIFF_COLS + ODDS_FEATURE_COLS

    train_c = fm_combined[fm_combined["tourney_date"] < pd.Timestamp("2024-01-01")]
    test_c = fm_combined[fm_combined["tourney_date"] >= pd.Timestamp("2024-01-01")]

    cb3 = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05, random_seed=42,
        verbose=0, thread_count=-1,
    )
    cb3.fit(train_c[FEAT_ALL], train_c["target"])
    pred3 = cb3.predict(test_c[FEAT_ALL]).astype(int)
    prob3 = cb3.predict_proba(test_c[FEAT_ALL])[:, 1]
    acc3 = accuracy_score(test_c["target"], pred3)
    auc3 = roc_auc_score(test_c["target"], prob3)
    print(f"Acc={acc3:.4f}, AUC={auc3:.4f} ({len(FEAT_ALL)} features)")
    print(f"  vs baseline: {(acc3-acc)*100:+.2f} pp accuracy, {(auc3-auc):+.4f} AUC")
except Exception as e:
    print(f"  Skipped (odds matrix not available): {e}")

# Feature importance for rally features
importances = cb2.get_feature_importance()
feat_imp = pd.Series(importances, index=FEAT_RALLY).sort_values(ascending=False)
print(f"\n--- Top 20 features ({len(FEAT_RALLY)}-feature model) ---")
for feat, imp in feat_imp.head(20).items():
    marker = " <-- RALLY" if feat in RALLY_DIFF_COLS else ""
    print(f"  {feat:40s}: {imp:.2f}{marker}")

# Where do rally features rank?
rally_ranks = {f: i+1 for i, (f, _) in enumerate(feat_imp.items())}
print(f"\n--- Rally feature ranks ---")
for col in RALLY_DIFF_COLS:
    rank = rally_ranks.get(col, "?")
    imp = feat_imp.get(col, 0)
    print(f"  {col:40s}: rank {rank:>3}, importance {imp:.2f}")

print("\nDONE.")
