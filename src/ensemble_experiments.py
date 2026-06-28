"""Model ensembling and combined feature experiments for WTA match prediction.

Tests:
1. LogReg + Surface MCP diffs (48 features)
2. Stacking ensemble (XGB + LogReg + CatBoost + RF -> LogReg meta)
3. Simple averaging ensemble (equal + optimized weights)
4. Stacking with surface MCP (48 feat for trees, 44 for LogReg)
5. Best ensemble + betting odds (if feasible)
6. Feature selection on LogReg (L1 regularization)
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd

sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
warnings.filterwarnings("ignore")

sys.path.insert(0, "/home/anita/Documents/Tennis/src")

from model import FEATURE_COLS
from surface_mcp_features import (
    build_surface_profiles,
    add_surface_mcp_features,
    SURFACE_MCP_DIFF_COLS,
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


def score(y_true, y_pred, y_prob):
    return accuracy_score(y_true, y_pred), roc_auc_score(y_true, y_prob)


# ============================================================================
# 0. LOAD CACHED DATA
# ============================================================================
print("=" * 72)
print("LOADING CACHED DATA")
print("=" * 72)

cache_dir = "/home/anita/Documents/Tennis/data/cache"
fm = pd.read_csv(f"{cache_dir}/feature_matrix.csv")
fm["tourney_date"] = pd.to_datetime(fm["tourney_date"])
matches_slim = pd.read_csv(f"{cache_dir}/matches_slim.csv")
matches_slim["tourney_date"] = pd.to_datetime(matches_slim["tourney_date"])

print(f"Feature matrix: {fm.shape}")
print(f"Matches slim: {matches_slim.shape}")

# Temporal split
mask = fm["tourney_date"] < pd.Timestamp("2024-01-01")
train_df = fm[mask].copy()
test_df = fm[~mask].copy()
print(f"\nTrain: {len(train_df):,} matches (pre-2024)")
print(f"Test:  {len(test_df):,} matches (2024)")

# Surface MCP profiles (built with cutoff to avoid leakage)
print("\nBuilding surface MCP profiles (cutoff 2024-01-01)...")
surf_prof, overall_prof = build_surface_profiles(cutoff_date="20240101")

# Add surface MCP features
fm_mcp = add_surface_mcp_features(fm, matches_slim, surf_prof, overall_prof)
fm_mcp[SURFACE_MCP_DIFF_COLS] = fm_mcp[SURFACE_MCP_DIFF_COLS].fillna(0)

train_mcp = fm_mcp[mask].copy()
test_mcp = fm_mcp[~mask].copy()

# Feature sets
FEAT_44 = list(FEATURE_COLS)
FEAT_48 = FEAT_44 + SURFACE_MCP_DIFF_COLS

X_train_44 = train_df[FEAT_44]
y_train = train_df["target"]
X_test_44 = test_df[FEAT_44]
y_test = test_df["target"]

X_train_48 = train_mcp[FEAT_44 + SURFACE_MCP_DIFF_COLS]
X_test_48 = test_mcp[FEAT_44 + SURFACE_MCP_DIFF_COLS]

# Store results
results = {}


# ============================================================================
# BASELINES
# ============================================================================
print("\n" + "=" * 72)
print("BASELINES")
print("=" * 72)

# LogReg baseline (44 features)
lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
lr.fit(X_train_44, y_train)
lr_pred = lr.predict(X_test_44)
lr_prob = lr.predict_proba(X_test_44)[:, 1]
acc_lr, auc_lr = score(y_test, lr_pred, lr_prob)
results["LogReg baseline (44 feat)"] = (acc_lr, auc_lr)
print(f"LogReg baseline: Acc={acc_lr:.4f}, AUC={auc_lr:.4f}")

# XGBoost baseline (44 features)
xgb = XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
    random_state=42, n_jobs=-1,
)
xgb.fit(X_train_44, y_train)
xgb_pred = xgb.predict(X_test_44)
xgb_prob = xgb.predict_proba(X_test_44)[:, 1]
acc_xgb, auc_xgb = score(y_test, xgb_pred, xgb_prob)
results["XGBoost baseline (44 feat)"] = (acc_xgb, auc_xgb)
print(f"XGBoost baseline: Acc={acc_xgb:.4f}, AUC={auc_xgb:.4f}")

# CatBoost baseline (44 features)
cb = CatBoostClassifier(
    iterations=500, depth=6, learning_rate=0.05, random_seed=42,
    verbose=0, thread_count=-1,
)
cb.fit(X_train_44, y_train)
cb_pred = cb.predict(X_test_44).astype(int)
cb_prob = cb.predict_proba(X_test_44)[:, 1]
acc_cb, auc_cb = score(y_test, cb_pred, cb_prob)
results["CatBoost baseline (44 feat)"] = (acc_cb, auc_cb)
print(f"CatBoost baseline: Acc={acc_cb:.4f}, AUC={auc_cb:.4f}")

# RF baseline
rf = RandomForestClassifier(
    n_estimators=500, max_depth=10, min_samples_leaf=10,
    random_state=42, n_jobs=-1,
)
rf.fit(X_train_44, y_train)
rf_pred = rf.predict(X_test_44)
rf_prob = rf.predict_proba(X_test_44)[:, 1]
acc_rf, auc_rf = score(y_test, rf_pred, rf_prob)
results["Random Forest baseline (44 feat)"] = (acc_rf, auc_rf)
print(f"RF baseline: Acc={acc_rf:.4f}, AUC={auc_rf:.4f}")


# ============================================================================
# EXPERIMENT 1: LogReg + Surface MCP (48 features)
# ============================================================================
print("\n" + "=" * 72)
print("EXPERIMENT 1: LogReg + Surface MCP (48 features)")
print("=" * 72)

lr_mcp = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
lr_mcp.fit(X_train_48, y_train)
lr_mcp_pred = lr_mcp.predict(X_test_48)
lr_mcp_prob = lr_mcp.predict_proba(X_test_48)[:, 1]
acc_lr_mcp, auc_lr_mcp = score(y_test, lr_mcp_pred, lr_mcp_prob)
results["LogReg + surface MCP (48 feat)"] = (acc_lr_mcp, auc_lr_mcp)
print(f"LogReg + MCP: Acc={acc_lr_mcp:.4f}, AUC={auc_lr_mcp:.4f}")
print(f"  vs baseline: {(acc_lr_mcp - acc_lr) * 100:+.2f} pp accuracy, "
      f"{(auc_lr_mcp - auc_lr):+.4f} AUC")


# ============================================================================
# EXPERIMENT 2: Stacking Ensemble (44 features)
# ============================================================================
print("\n" + "=" * 72)
print("EXPERIMENT 2: Stacking Ensemble (44 features)")
print("=" * 72)


def make_level0_models():
    return {
        "xgb": XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ),
        "lr": LogisticRegression(max_iter=2000, C=1.0, random_state=42),
        "cb": CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05, random_seed=42,
            verbose=0, thread_count=-1,
        ),
        "rf": RandomForestClassifier(
            n_estimators=500, max_depth=10, min_samples_leaf=10,
            random_state=42, n_jobs=-1,
        ),
    }


model_names = ["xgb", "lr", "cb", "rf"]

print("Building OOF predictions (5-fold CV)...")
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_44 = np.zeros((len(X_train_44), 4))

for fold_i, (tr_idx, val_idx) in enumerate(kfold.split(X_train_44, y_train)):
    print(f"  Fold {fold_i + 1}/5...")
    X_tr = X_train_44.iloc[tr_idx]
    y_tr = y_train.iloc[tr_idx]
    X_val = X_train_44.iloc[val_idx]

    models = make_level0_models()
    for j, name in enumerate(model_names):
        m = models[name]
        m.fit(X_tr, y_tr)
        oof_44[val_idx, j] = m.predict_proba(X_val)[:, 1]

# Train meta-learner
meta_lr = LogisticRegression(max_iter=1000, random_state=42)
meta_lr.fit(oof_44, y_train)

# OOF stacking score
oof_meta_prob = meta_lr.predict_proba(oof_44)[:, 1]
oof_acc = accuracy_score(y_train, (oof_meta_prob >= 0.5).astype(int))
oof_auc = roc_auc_score(y_train, oof_meta_prob)
print(f"  Stacking OOF: Acc={oof_acc:.4f}, AUC={oof_auc:.4f}")

# Train final level-0 models on full training set, get test predictions
print("Training final level-0 models on full training set...")
final_models = make_level0_models()
test_preds_l0 = np.zeros((len(X_test_44), 4))

for j, name in enumerate(model_names):
    m = final_models[name]
    m.fit(X_train_44, y_train)
    test_preds_l0[:, j] = m.predict_proba(X_test_44)[:, 1]

# Level-1 meta prediction
stack_prob = meta_lr.predict_proba(test_preds_l0)[:, 1]
stack_pred = (stack_prob >= 0.5).astype(int)
acc_stack, auc_stack = score(y_test, stack_pred, stack_prob)
results["Stacking ensemble (44 feat)"] = (acc_stack, auc_stack)
print(f"\nStacking ensemble: Acc={acc_stack:.4f}, AUC={auc_stack:.4f}")
print(f"  Meta-learner weights: {dict(zip(model_names, meta_lr.coef_[0].round(4)))}")


# ============================================================================
# EXPERIMENT 3: Simple Averaging Ensemble
# ============================================================================
print("\n" + "=" * 72)
print("EXPERIMENT 3: Simple Averaging Ensemble")
print("=" * 72)

# Use the test predictions from the 3 main models
probs_3 = np.column_stack([xgb_prob, lr_prob, cb_prob])

# Equal weight average
avg_prob = probs_3.mean(axis=1)
avg_pred = (avg_prob >= 0.5).astype(int)
acc_avg, auc_avg = score(y_test, avg_pred, avg_prob)
results["Simple avg ensemble (3 models)"] = (acc_avg, auc_avg)
print(f"Equal-weight avg (XGB/LR/CB): Acc={acc_avg:.4f}, AUC={auc_avg:.4f}")

# Also test 4-model average (including RF)
probs_4 = np.column_stack([xgb_prob, lr_prob, cb_prob, rf_prob])
avg4_prob = probs_4.mean(axis=1)
avg4_pred = (avg4_prob >= 0.5).astype(int)
acc_avg4, auc_avg4 = score(y_test, avg4_pred, avg4_prob)
print(f"Equal-weight avg (XGB/LR/CB/RF): Acc={acc_avg4:.4f}, AUC={auc_avg4:.4f}")

# Optimized weight search using OOF predictions
print("\nGrid search for optimal weights (3 models) on OOF predictions...")
oof_3 = oof_44[:, :3]  # columns: xgb, lr, cb

best_w = None
best_oof_auc = 0

for w1 in np.arange(0.0, 1.05, 0.05):
    for w2 in np.arange(0.0, 1.05 - w1, 0.05):
        w3 = 1.0 - w1 - w2
        if w3 < -0.01:
            continue
        w = np.array([w1, w2, max(0, w3)])
        combo = (oof_3 * w).sum(axis=1)
        auc_val = roc_auc_score(y_train, combo)
        if auc_val > best_oof_auc:
            best_oof_auc = auc_val
            best_w = w.copy()

print(f"  Best OOF weights: XGB={best_w[0]:.2f}, LR={best_w[1]:.2f}, CB={best_w[2]:.2f}")
print(f"  Best OOF AUC: {best_oof_auc:.4f}")

# Apply optimized weights to test set
opt_prob = (probs_3 * best_w).sum(axis=1)
opt_pred = (opt_prob >= 0.5).astype(int)
acc_opt, auc_opt = score(y_test, opt_pred, opt_prob)
results["Weighted avg ensemble (optimized)"] = (acc_opt, auc_opt)
print(f"Optimized-weight avg: Acc={acc_opt:.4f}, AUC={auc_opt:.4f}")

# Also optimize 4-model weights
print("\nGrid search for optimal weights (4 models)...")
best_w4 = None
best_oof_auc4 = 0

for w1 in np.arange(0.0, 1.05, 0.1):
    for w2 in np.arange(0.0, 1.05 - w1, 0.1):
        for w3 in np.arange(0.0, 1.05 - w1 - w2, 0.1):
            w4 = 1.0 - w1 - w2 - w3
            if w4 < -0.01:
                continue
            w = np.array([w1, w2, w3, max(0, w4)])
            combo = (oof_44 * w).sum(axis=1)
            auc_val = roc_auc_score(y_train, combo)
            if auc_val > best_oof_auc4:
                best_oof_auc4 = auc_val
                best_w4 = w.copy()

print(f"  Best 4-model OOF weights: XGB={best_w4[0]:.2f}, LR={best_w4[1]:.2f}, "
      f"CB={best_w4[2]:.2f}, RF={best_w4[3]:.2f}")

opt4_prob = (probs_4 * best_w4).sum(axis=1)
opt4_pred = (opt4_prob >= 0.5).astype(int)
acc_opt4, auc_opt4 = score(y_test, opt4_pred, opt4_prob)
results["Weighted avg ensemble (4 models)"] = (acc_opt4, auc_opt4)
print(f"  Optimized 4-model avg: Acc={acc_opt4:.4f}, AUC={auc_opt4:.4f}")


# ============================================================================
# EXPERIMENT 4: Stacking with Surface MCP
# ============================================================================
print("\n" + "=" * 72)
print("EXPERIMENT 4: Stacking with Surface MCP (mixed features)")
print("=" * 72)
print("Trees use 48 features, LogReg uses 44 features")

print("Building mixed OOF predictions (5-fold CV)...")
kfold2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_mixed = np.zeros((len(X_train_48), 4))

for fold_i, (tr_idx, val_idx) in enumerate(kfold2.split(X_train_48, y_train)):
    print(f"  Fold {fold_i + 1}/5...")
    # Trees get 48 features
    X_tr_48 = X_train_48.iloc[tr_idx]
    X_val_48 = X_train_48.iloc[val_idx]
    # LogReg gets 44 features
    X_tr_44 = X_train_44.iloc[tr_idx]
    X_val_44 = X_train_44.iloc[val_idx]
    y_tr = y_train.iloc[tr_idx]

    # XGB (48 feat)
    m_xgb = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
    m_xgb.fit(X_tr_48, y_tr)
    oof_mixed[val_idx, 0] = m_xgb.predict_proba(X_val_48)[:, 1]

    # LR (44 feat)
    m_lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    m_lr.fit(X_tr_44, y_tr)
    oof_mixed[val_idx, 1] = m_lr.predict_proba(X_val_44)[:, 1]

    # CB (48 feat)
    m_cb = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05, random_seed=42,
        verbose=0, thread_count=-1,
    )
    m_cb.fit(X_tr_48, y_tr)
    oof_mixed[val_idx, 2] = m_cb.predict_proba(X_val_48)[:, 1]

    # RF (48 feat)
    m_rf = RandomForestClassifier(
        n_estimators=500, max_depth=10, min_samples_leaf=10,
        random_state=42, n_jobs=-1,
    )
    m_rf.fit(X_tr_48, y_tr)
    oof_mixed[val_idx, 3] = m_rf.predict_proba(X_val_48)[:, 1]

# Train meta-learner on mixed OOF
meta_lr_mixed = LogisticRegression(max_iter=1000, random_state=42)
meta_lr_mixed.fit(oof_mixed, y_train)

# Train final models on full training set
print("Training final mixed models on full training set...")

xgb_48 = XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
    random_state=42, n_jobs=-1,
)
xgb_48.fit(X_train_48, y_train)

cb_48 = CatBoostClassifier(
    iterations=500, depth=6, learning_rate=0.05, random_seed=42,
    verbose=0, thread_count=-1,
)
cb_48.fit(X_train_48, y_train)

rf_48 = RandomForestClassifier(
    n_estimators=500, max_depth=10, min_samples_leaf=10,
    random_state=42, n_jobs=-1,
)
rf_48.fit(X_train_48, y_train)

test_preds_mixed = np.zeros((len(X_test_48), 4))
test_preds_mixed[:, 0] = xgb_48.predict_proba(X_test_48)[:, 1]
test_preds_mixed[:, 1] = lr.predict_proba(X_test_44)[:, 1]  # 44 feat LR
test_preds_mixed[:, 2] = cb_48.predict_proba(X_test_48)[:, 1]
test_preds_mixed[:, 3] = rf_48.predict_proba(X_test_48)[:, 1]

stack_mcp_prob = meta_lr_mixed.predict_proba(test_preds_mixed)[:, 1]
stack_mcp_pred = (stack_mcp_prob >= 0.5).astype(int)
acc_stack_mcp, auc_stack_mcp = score(y_test, stack_mcp_pred, stack_mcp_prob)
results["Stacking + surface MCP (mixed)"] = (acc_stack_mcp, auc_stack_mcp)
print(f"\nStacking + MCP: Acc={acc_stack_mcp:.4f}, AUC={auc_stack_mcp:.4f}")
print(f"  Meta-learner weights: {dict(zip(model_names, meta_lr_mixed.coef_[0].round(4)))}")


# ============================================================================
# EXPERIMENT 5: Best ensemble + betting odds
# ============================================================================
print("\n" + "=" * 72)
print("EXPERIMENT 5: Checking betting odds feasibility")
print("=" * 72)

odds_path = "/home/anita/Documents/Tennis/data/odds/wta_2020_2026_combined.csv"
try:
    odds_df = pd.read_csv(odds_path)
    print(f"Loaded odds data: {len(odds_df)} rows")

    # Check what odds columns exist
    odds_cols = [c for c in odds_df.columns if any(
        kw in c.lower() for kw in ["odds", "b365", "ps", "pinnacle", "avg"]
    )]
    print(f"Odds-related columns: {odds_cols}")

    has_odds = [c for c in fm.columns if "odds" in c.lower() or "b365" in c.lower()]
    print(f"Feature matrix odds columns: {has_odds}")

    if not has_odds:
        print("\nOdds features not in feature matrix. Matching odds to Sackmann data")
        print("requires last-name + date-window matching (complex setup).")
        print("Skipping odds experiment -- would need dedicated matching pipeline.")
        results["Best ensemble + odds"] = ("SKIPPED", "SKIPPED")
except Exception as e:
    print(f"Could not load odds data: {e}")
    results["Best ensemble + odds"] = ("SKIPPED", "SKIPPED")


# ============================================================================
# EXPERIMENT 6: Feature Selection on LogReg (L1 regularization)
# ============================================================================
print("\n" + "=" * 72)
print("EXPERIMENT 6: LogReg Feature Selection (L1 / Lasso)")
print("=" * 72)

print("\nSweeping L1 (Lasso) regularization strength...")
best_c = None
best_l1_auc = 0

kfold_l1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for C_val in [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
    cv_aucs = []
    for tr_idx, val_idx in kfold_l1.split(X_train_44, y_train):
        lr_l1 = LogisticRegression(
            max_iter=2000, C=C_val, penalty="l1", solver="saga", random_state=42
        )
        lr_l1.fit(X_train_44.iloc[tr_idx], y_train.iloc[tr_idx])
        val_prob = lr_l1.predict_proba(X_train_44.iloc[val_idx])[:, 1]
        cv_aucs.append(roc_auc_score(y_train.iloc[val_idx], val_prob))
    mean_auc = np.mean(cv_aucs)
    if mean_auc > best_l1_auc:
        best_l1_auc = mean_auc
        best_c = C_val
    print(f"  C={C_val:7.3f}: CV AUC={mean_auc:.4f}")

print(f"\nBest C={best_c} (CV AUC={best_l1_auc:.4f})")

# Train final L1 model with best C
lr_l1_final = LogisticRegression(
    max_iter=2000, C=best_c, penalty="l1", solver="saga", random_state=42
)
lr_l1_final.fit(X_train_44, y_train)

# Check which features were kept/dropped
coefs = pd.Series(lr_l1_final.coef_[0], index=FEAT_44)
kept = coefs[coefs != 0]
dropped = coefs[coefs == 0]
print(f"\nFeatures kept: {len(kept)} / {len(FEAT_44)}")
print(f"Features dropped ({len(dropped)}): {list(dropped.index)}")
print(f"\nTop 10 features by absolute coefficient:")
top_feats = kept.abs().sort_values(ascending=False).head(10)
for feat, val in top_feats.items():
    print(f"  {feat:30s}: {coefs[feat]:+.4f}")

l1_pred = lr_l1_final.predict(X_test_44)
l1_prob = lr_l1_final.predict_proba(X_test_44)[:, 1]
acc_l1, auc_l1 = score(y_test, l1_pred, l1_prob)
results["LogReg L1 feature selection"] = (acc_l1, auc_l1)
print(f"\nLogReg L1 (C={best_c}): Acc={acc_l1:.4f}, AUC={auc_l1:.4f}")

# L1 on 48 features
print("\n--- L1 on 48 features (with surface MCP) ---")
lr_l1_48 = LogisticRegression(
    max_iter=2000, C=best_c, penalty="l1", solver="saga", random_state=42
)
lr_l1_48.fit(X_train_48, y_train)
coefs_48 = pd.Series(lr_l1_48.coef_[0], index=FEAT_48)
kept_48 = coefs_48[coefs_48 != 0]
dropped_48 = coefs_48[coefs_48 == 0]
print(f"Features kept: {len(kept_48)} / {len(FEAT_48)}")

for col in SURFACE_MCP_DIFF_COLS:
    status = "KEPT" if coefs_48[col] != 0 else "DROPPED"
    print(f"  {col}: {status} (coef={coefs_48[col]:+.4f})")

l1_48_pred = lr_l1_48.predict(X_test_48)
l1_48_prob = lr_l1_48.predict_proba(X_test_48)[:, 1]
acc_l1_48, auc_l1_48 = score(y_test, l1_48_pred, l1_48_prob)
results["LogReg L1 (48 feat, with MCP)"] = (acc_l1_48, auc_l1_48)
print(f"LogReg L1 48-feat: Acc={acc_l1_48:.4f}, AUC={auc_l1_48:.4f}")


# ============================================================================
# COMPREHENSIVE RESULTS TABLE
# ============================================================================
print("\n" + "=" * 72)
print("COMPREHENSIVE RESULTS TABLE")
print("=" * 72)

baseline_acc = acc_lr
baseline_auc = auc_lr

ordered = [
    "LogReg baseline (44 feat)",
    "XGBoost baseline (44 feat)",
    "CatBoost baseline (44 feat)",
    "Random Forest baseline (44 feat)",
    "LogReg + surface MCP (48 feat)",
    "LogReg L1 feature selection",
    "LogReg L1 (48 feat, with MCP)",
    "Simple avg ensemble (3 models)",
    "Weighted avg ensemble (optimized)",
    "Weighted avg ensemble (4 models)",
    "Stacking ensemble (44 feat)",
    "Stacking + surface MCP (mixed)",
]

print(f"\n{'Configuration':<42s} | {'Accuracy':>8s} | {'AUC':>7s} | {'vs LogReg baseline':>18s}")
print("-" * 42 + "-+-" + "-" * 8 + "-+-" + "-" * 7 + "-+-" + "-" * 18)

for name in ordered:
    if name not in results:
        continue
    acc, auc = results[name]
    if acc == "SKIPPED":
        print(f"{name:<42s} | {'SKIPPED':>8s} | {'SKIPPED':>7s} | {'N/A':>18s}")
        continue
    diff = (acc - baseline_acc) * 100
    diff_str = f"{diff:+.2f} pp" if name != "LogReg baseline (44 feat)" else "--"
    print(f"{name:<42s} | {acc * 100:>7.2f}% | {auc:>.4f} | {diff_str:>18s}")

# Find best by AUC
valid = {k: v for k, v in results.items() if v[0] != "SKIPPED"}
best_by_auc = max(valid, key=lambda k: valid[k][1])
best_by_acc = max(valid, key=lambda k: valid[k][0])

print(f"\n{'=' * 72}")
print(f"BEST BY AUC: {best_by_auc}")
ba, bu = valid[best_by_auc]
print(f"  Accuracy: {ba * 100:.2f}%  |  AUC: {bu:.4f}")
print(f"  vs LogReg baseline: {(ba - baseline_acc) * 100:+.2f} pp accuracy, "
      f"{(bu - baseline_auc):+.4f} AUC")

if best_by_acc != best_by_auc:
    print(f"\nBEST BY ACCURACY: {best_by_acc}")
    ba2, bu2 = valid[best_by_acc]
    print(f"  Accuracy: {ba2 * 100:.2f}%  |  AUC: {bu2:.4f}")
    print(f"  vs LogReg baseline: {(ba2 - baseline_acc) * 100:+.2f} pp accuracy, "
          f"{(bu2 - baseline_auc):+.4f} AUC")
print(f"{'=' * 72}")

# Model prediction correlation
print("\n--- Model prediction correlation matrix ---")
pred_df = pd.DataFrame({
    "XGBoost": xgb_prob,
    "LogReg": lr_prob,
    "CatBoost": cb_prob,
    "RF": rf_prob,
})
print(pred_df.corr().round(3).to_string())

# Agreement analysis
agree_all = ((xgb_pred == lr_pred) & (lr_pred == cb_pred)).mean()
print(f"\nAll 3 models (XGB/LR/CB) agree: {agree_all * 100:.1f}% of test matches")

agree_mask = (xgb_pred == lr_pred) & (lr_pred == cb_pred)
if agree_mask.sum() > 0:
    acc_agree = accuracy_score(y_test[agree_mask], lr_pred[agree_mask])
    print(f"Accuracy when all agree: {acc_agree * 100:.1f}% ({agree_mask.sum()} matches)")
if (~agree_mask).sum() > 0:
    acc_disagree = accuracy_score(y_test[~agree_mask], avg_pred[~agree_mask])
    print(f"Accuracy when they disagree (ensemble vote): {acc_disagree * 100:.1f}% "
          f"({(~agree_mask).sum()} matches)")

print("\nDONE.")
