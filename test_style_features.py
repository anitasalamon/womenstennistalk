"""WTA Prediction Pipeline — Player Style Embeddings Experiment.

Compares model accuracy with and without player style features.
- Baseline: 44 features (ELO, serve stats, momentum, etc.)
- Enhanced: 44 + style features (cluster IDs, style profiles, matchup features)

Style features are computed with strict temporal ordering (no data leakage).
Clusters are fit on training data (pre-2024) only.
"""

import sys
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from src.data_loader import load_matches
from src.features import (
    compute_elo,
    compute_rolling_win_pct,
    compute_head_to_head,
    compute_rolling_serve_stats,
    compute_momentum,
    build_feature_matrix,
)
from src.model import (
    FEATURE_COLS,
    temporal_train_test_split,
    train_model,
    evaluate_model,
)
from src.player_styles import (
    compute_player_style_profiles,
    fit_style_clusters,
    assign_style_clusters,
    compute_style_matchup_features,
    build_style_features,
    STYLE_FEATURE_COLS,
    STYLE_DIMENSIONS,
    N_CLUSTERS,
)


# ===================================================================
# Step 1: Load data
# ===================================================================
print("=" * 65)
print("WTA Prediction — Player Style Embeddings Experiment")
print("=" * 65)

print("\n[1/9] Loading match data (1985-2024)...")
matches = load_matches(start_year=1985, end_year=2024)
print(f"  Loaded {len(matches):,} matches")
print(f"  Date range: {matches['tourney_date'].min().date()} "
      f"to {matches['tourney_date'].max().date()}")

# ===================================================================
# Step 2-6: Standard feature pipeline
# ===================================================================
print("\n[2/9] Computing ELO ratings...")
matches = compute_elo(matches)

print("[3/9] Computing rolling win percentages...")
matches = compute_rolling_win_pct(matches, windows=(10, 25, 50))

print("[4/9] Computing head-to-head records...")
matches = compute_head_to_head(matches)

print("[5/9] Computing rolling serve/return statistics...")
matches = compute_rolling_serve_stats(matches)

print("[6/9] Computing momentum features...")
matches = compute_momentum(matches)

# ===================================================================
# Step 7: Compute player style profiles
# ===================================================================
print("\n[7/9] Computing player style profiles (rolling 30-match window)...")
matches = compute_player_style_profiles(matches)

# Show coverage of style profiles
w_style_cols = [f"winner_style_{d}" for d in STYLE_DIMENSIONS]
style_coverage = matches[w_style_cols].notna().all(axis=1).mean()
print(f"  Style profile coverage (winner): {style_coverage:.1%}")

# ===================================================================
# Step 8: Fit clusters and assign style IDs
# ===================================================================
print("\n[8/9] Fitting style clusters on training data (pre-2024)...")
train_mask = matches["tourney_date"] < pd.Timestamp("2024-01-01")
print(f"  Training matches: {train_mask.sum():,}")
print(f"  Test matches (2024): {(~train_mask).sum():,}")

kmeans, scaler = fit_style_clusters(matches, train_mask, n_clusters=N_CLUSTERS)

# Print cluster center descriptions
print("\n  Cluster center style profiles (standardized):")
center_df = pd.DataFrame(kmeans.cluster_centers_, columns=STYLE_DIMENSIONS)
for i in range(N_CLUSTERS):
    top_dims = center_df.iloc[i].abs().nlargest(3).index.tolist()
    signs = [("+" if center_df.iloc[i][d] > 0 else "-") + d for d in top_dims]
    print(f"    Cluster {i}: {', '.join(signs)}")

# Assign clusters to all matches
matches = assign_style_clusters(matches, kmeans, scaler)

# Show cluster distribution
w_clusters = matches.loc[train_mask, "winner_style_cluster"]
valid_clusters = w_clusters[w_clusters >= 0]
print(f"\n  Cluster assignment rate: {(w_clusters >= 0).mean():.1%}")
print(f"  Cluster distribution (training winners): "
      f"{dict(zip(*np.unique(valid_clusters, return_counts=True)))}")

# ===================================================================
# Step 9: Compute matchup features
# ===================================================================
print("\n[9/9] Computing style matchup features...")
matches = compute_style_matchup_features(matches, train_mask)

# ===================================================================
# Build feature matrices
# ===================================================================
print("\n" + "-" * 65)
print("Building feature matrices...")
print("-" * 65)

# Standard feature matrix (with random p1/p2 swap)
df = build_feature_matrix(matches)

# Reproduce the same swap for style features
rng = np.random.RandomState(42)
swap = rng.randint(0, 2, size=len(matches)).astype(bool)

# Build style features and merge
style_df = build_style_features(matches, swap)
for col in style_df.columns:
    df[col] = style_df[col].values

print(f"  Feature matrix: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"  Baseline features: {len(FEATURE_COLS)}")
print(f"  Style features: {len(STYLE_FEATURE_COLS)}")
print(f"  Total features: {len(FEATURE_COLS) + len(STYLE_FEATURE_COLS)}")

# ===================================================================
# Temporal train/test split — train pre-2024, test on 2024
# ===================================================================
TEST_START = "2024-01-01"

train, test = temporal_train_test_split(df, test_start_date=TEST_START)
print(f"\n  Train: {len(train):,} matches (before 2024)")
print(f"  Test:  {len(test):,} matches (2024)")

# ===================================================================
# BASELINE MODEL (44 features)
# ===================================================================
print("\n" + "=" * 65)
print("BASELINE MODEL (44 features)")
print("=" * 65)

model_base = train_model(train, feature_cols=FEATURE_COLS)

print("\n-- 2024 Test Set --")
results_base = evaluate_model(model_base, test, feature_cols=FEATURE_COLS)

# ===================================================================
# ENHANCED MODEL (44 + style features)
# ===================================================================
ALL_FEATURE_COLS = FEATURE_COLS + STYLE_FEATURE_COLS

# Handle NaN in style features
train_filled = train.copy()
test_filled = test.copy()

style_medians = {}
for col in STYLE_FEATURE_COLS:
    med = train_filled[col].median()
    if pd.isna(med):
        med = 0.0
    style_medians[col] = med
    train_filled[col] = train_filled[col].fillna(med)
    test_filled[col] = test_filled[col].fillna(med)

print("\n" + "=" * 65)
print(f"ENHANCED MODEL (44 + {len(STYLE_FEATURE_COLS)} style features = {len(ALL_FEATURE_COLS)} features)")
print("=" * 65)

model_enh = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)
model_enh.fit(train_filled[ALL_FEATURE_COLS], train_filled["target"])

X_test = test_filled[ALL_FEATURE_COLS]
y_test = test_filled["target"]
y_pred = model_enh.predict(X_test)
y_prob = model_enh.predict_proba(X_test)[:, 1]

acc_enh = accuracy_score(y_test, y_pred)
auc_enh = roc_auc_score(y_test, y_prob)

print(f"\nTest Accuracy: {acc_enh:.4f}")
print(f"Test AUC-ROC:  {auc_enh:.4f}")
print(f"Test samples:  {len(y_test)}")
print()
print(classification_report(y_test, y_pred, target_names=["Player 2 wins", "Player 1 wins"]))

# ===================================================================
# Feature importances for style features
# ===================================================================
importances = model_enh.feature_importances_
feat_imp = pd.Series(importances, index=ALL_FEATURE_COLS).sort_values(ascending=False)

print("\n-- Top 15 feature importances (enhanced model) --")
for feat, imp in feat_imp.head(15).items():
    marker = " <-- STYLE" if feat in STYLE_FEATURE_COLS else ""
    print(f"  {feat:<35s} {imp:.4f}{marker}")

print("\n-- Style feature importances (ranked) --")
style_imps = feat_imp[feat_imp.index.isin(STYLE_FEATURE_COLS)].sort_values(ascending=False)
for feat, imp in style_imps.items():
    rank = list(feat_imp.index).index(feat) + 1
    print(f"  {feat:<35s} importance={imp:.4f}  (rank {rank}/{len(ALL_FEATURE_COLS)})")

# ===================================================================
# Summary
# ===================================================================
print("\n" + "=" * 65)
print("RESULTS SUMMARY")
print("=" * 65)

acc_base = results_base["accuracy"]
auc_base = results_base["auc"]

print(f"\n  Baseline model ({len(FEATURE_COLS)} features):")
print(f"    Accuracy:  {acc_base:.4f} ({acc_base*100:.2f}%)")
print(f"    AUC-ROC:   {auc_base:.4f}")

print(f"\n  Enhanced model ({len(ALL_FEATURE_COLS)} features, +{len(STYLE_FEATURE_COLS)} style):")
print(f"    Accuracy:  {acc_enh:.4f} ({acc_enh*100:.2f}%)")
print(f"    AUC-ROC:   {auc_enh:.4f}")

delta_acc = acc_enh - acc_base
delta_auc = auc_enh - auc_base
print(f"\n  Delta (enhanced - baseline):")
print(f"    Accuracy: {delta_acc:+.4f} ({delta_acc*100:+.2f} pp)")
print(f"    AUC-ROC:  {delta_auc:+.4f}")

if delta_acc > 0.005:
    verdict = "Style features provide a MEANINGFUL improvement."
elif delta_acc > 0:
    verdict = "Style features provide a marginal improvement."
elif delta_acc > -0.005:
    verdict = "Style features have NO significant effect."
else:
    verdict = "Style features HURT accuracy — likely adding noise."

print(f"\n  Verdict: {verdict}")
print("\nDone!")
