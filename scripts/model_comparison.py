"""Compare multiple model architectures for WTA match prediction.

Tests XGBoost, LightGBM, Random Forest, Logistic Regression, MLP, and CatBoost
on the same 44-feature set with temporal train/test split (pre-2024 / 2024).
Then re-tests top models with leakage-free MCP features added.
"""

import sys
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, '/home/anita/Documents/Tennis/src')
from data_loader import load_matches
from features import (compute_elo, compute_rolling_win_pct, compute_head_to_head,
                       compute_rolling_serve_stats, compute_momentum, build_feature_matrix)
from model import FEATURE_COLS, temporal_train_test_split
from mcp_features import build_player_profiles, add_mcp_features, STYLE_METRICS

from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# ============================================================
# 1. Load and prepare data
# ============================================================
print("=" * 70)
print("LOADING AND PREPARING DATA")
print("=" * 70)

matches = load_matches(end_year=2024)
print(f"Loaded {len(matches)} matches")

# Feature engineering pipeline
print("Computing ELO ratings...")
matches = compute_elo(matches)
print("Computing rolling win percentages...")
matches = compute_rolling_win_pct(matches)
print("Computing head-to-head records...")
matches = compute_head_to_head(matches)
print("Computing rolling serve stats...")
matches = compute_rolling_serve_stats(matches)
print("Computing momentum features...")
matches = compute_momentum(matches)

print("Building feature matrix...")
fm = build_feature_matrix(matches)
print(f"Feature matrix: {fm.shape}")

# Temporal split: train on pre-2024, test on 2024
train, test = temporal_train_test_split(fm, test_start_date="2024-01-01")
print(f"Train: {len(train)} matches (pre-2024)")
print(f"Test:  {len(test)} matches (2024)")

X_train = train[FEATURE_COLS]
y_train = train["target"]
X_test = test[FEATURE_COLS]
y_test = test["target"]

# Scaled versions for models that need it
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLS, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLS, index=X_test.index)


# ============================================================
# 2. Define models
# ============================================================
models = {
    "XGBoost (baseline)": XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=10,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    ),
    "Logistic Regression": LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
    ),
    "Neural Net (MLP)": MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    ),
    "CatBoost": CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        random_seed=42,
        verbose=0,
    ),
}

# Models that need scaled data
needs_scaling = {"Logistic Regression", "Neural Net (MLP)"}


# ============================================================
# 3. Train and evaluate each model
# ============================================================
print("\n" + "=" * 70)
print("MODEL COMPARISON (44 base features, 2024 test set)")
print("=" * 70)

results = {}
baseline_acc = 0.6623
baseline_auc = 0.7220

for name, model in models.items():
    print(f"\nTraining {name}...")
    t0 = time.time()

    if name in needs_scaling:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    elapsed = time.time() - t0
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results[name] = {"accuracy": acc, "auc": auc, "time": elapsed}
    print(f"  Accuracy: {acc:.4f}  AUC: {auc:.4f}  Time: {elapsed:.1f}s")


# ============================================================
# 4. Build leakage-free MCP profiles and test top models + MCP
# ============================================================
print("\n" + "=" * 70)
print("BUILDING LEAKAGE-FREE MCP PROFILES (cutoff_date=20240101)")
print("=" * 70)

profiles_df = build_player_profiles(cutoff_date="20240101")

# Add MCP features to feature matrix
fm_mcp = add_mcp_features(fm.copy(), matches, profiles_df)

# Use only the 7 unique diff features (not p1/p2 individual values to keep it clean)
MCP_DIFF_COLS = [f"mcp_{m}_diff" for m in [
    "winner_rate", "fh_winner_pct", "fh_ue_pct",
    "net_approach_rate", "net_win_rate", "serve_variety", "rally_dominance"
]]

COMBINED_COLS = FEATURE_COLS + MCP_DIFF_COLS

# Fill NaN MCP features with 0 (no style info = neutral)
for col in MCP_DIFF_COLS:
    fm_mcp[col] = fm_mcp[col].fillna(0)

train_mcp, test_mcp = temporal_train_test_split(fm_mcp, test_start_date="2024-01-01")

X_train_mcp = train_mcp[COMBINED_COLS]
y_train_mcp = train_mcp["target"]
X_test_mcp = test_mcp[COMBINED_COLS]
y_test_mcp = test_mcp["target"]

# Scaled versions
scaler_mcp = StandardScaler()
X_train_mcp_scaled = pd.DataFrame(scaler_mcp.fit_transform(X_train_mcp), columns=COMBINED_COLS, index=X_train_mcp.index)
X_test_mcp_scaled = pd.DataFrame(scaler_mcp.transform(X_test_mcp), columns=COMBINED_COLS, index=X_test_mcp.index)

# Test models that matched or beat baseline with MCP features
print("\nTesting models with MCP diff features added...")
mcp_results = {}

# Determine which models to re-test with MCP (those that match or beat baseline accuracy)
eligible = [name for name, r in results.items() if r["accuracy"] >= baseline_acc - 0.005]
# Always include the baseline
if "XGBoost (baseline)" not in eligible:
    eligible.append("XGBoost (baseline)")

# Also test all models for completeness
models_mcp = {
    "XGBoost + MCP": XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    ),
    "LightGBM + MCP": LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        random_state=42, n_jobs=-1, verbose=-1,
    ),
    "Random Forest + MCP": RandomForestClassifier(
        n_estimators=500, max_depth=12, min_samples_leaf=10,
        max_features="sqrt", random_state=42, n_jobs=-1,
    ),
    "Logistic Reg + MCP": LogisticRegression(
        C=1.0, max_iter=1000, random_state=42,
    ),
    "Neural Net + MCP": MLPClassifier(
        hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
        learning_rate_init=0.001, max_iter=300, early_stopping=True,
        validation_fraction=0.15, random_state=42,
    ),
    "CatBoost + MCP": CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05,
        random_seed=42, verbose=0,
    ),
}

needs_scaling_mcp = {"Logistic Reg + MCP", "Neural Net + MCP"}

for name, model in models_mcp.items():
    print(f"\nTraining {name}...")
    t0 = time.time()

    if name in needs_scaling_mcp:
        model.fit(X_train_mcp_scaled, y_train_mcp)
        y_pred = model.predict(X_test_mcp_scaled)
        y_prob = model.predict_proba(X_test_mcp_scaled)[:, 1]
    else:
        model.fit(X_train_mcp, y_train_mcp)
        y_pred = model.predict(X_test_mcp)
        y_prob = model.predict_proba(X_test_mcp)[:, 1]

    elapsed = time.time() - t0
    acc = accuracy_score(y_test_mcp, y_pred)
    auc = roc_auc_score(y_test_mcp, y_prob)

    mcp_results[name] = {"accuracy": acc, "auc": auc, "time": elapsed}
    print(f"  Accuracy: {acc:.4f}  AUC: {auc:.4f}  Time: {elapsed:.1f}s")


# ============================================================
# 5. Print final comparison table
# ============================================================
print("\n\n" + "=" * 70)
print("FINAL MODEL COMPARISON TABLE")
print(f"Test set: 2024 ({len(test)} matches)")
print("=" * 70)

print(f"\n{'Model':<28} | {'Accuracy':>8} | {'AUC-ROC':>7} | {'vs Baseline':>11}")
print("-" * 28 + "-+-" + "-" * 8 + "-+-" + "-" * 7 + "-+-" + "-" * 11)

# Print base models
for name, r in results.items():
    acc_str = f"{r['accuracy']*100:.2f}%"
    auc_str = f"{r['auc']:.4f}"
    if name == "XGBoost (baseline)":
        diff_str = " --"
    else:
        diff_pp = (r['accuracy'] - baseline_acc) * 100
        sign = "+" if diff_pp >= 0 else ""
        diff_str = f"{sign}{diff_pp:.2f} pp"
    print(f"{name:<28} | {acc_str:>8} | {auc_str:>7} | {diff_str:>11}")

print("-" * 28 + "-+-" + "-" * 8 + "-+-" + "-" * 7 + "-+-" + "-" * 11)

# Print MCP models
for name, r in mcp_results.items():
    acc_str = f"{r['accuracy']*100:.2f}%"
    auc_str = f"{r['auc']:.4f}"
    diff_pp = (r['accuracy'] - baseline_acc) * 100
    sign = "+" if diff_pp >= 0 else ""
    diff_str = f"{sign}{diff_pp:.2f} pp"
    print(f"{name:<28} | {acc_str:>8} | {auc_str:>7} | {diff_str:>11}")

# Summary
print("\n" + "=" * 70)
all_results = {**results, **mcp_results}
best_name = max(all_results, key=lambda k: all_results[k]["accuracy"])
best = all_results[best_name]
print(f"BEST MODEL: {best_name}")
print(f"  Accuracy: {best['accuracy']*100:.2f}%  AUC: {best['auc']:.4f}")
print(f"  vs Baseline: {(best['accuracy'] - baseline_acc)*100:+.2f} pp accuracy, "
      f"{best['auc'] - baseline_auc:+.4f} AUC")
print("=" * 70)
