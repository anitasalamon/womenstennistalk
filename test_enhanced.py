"""Enhanced WTA prediction pipeline with weather features.

Compares model accuracy with and without weather features.
Weather data is fetched only for 2015-2024 to reduce API call volume
(older matches are less likely to benefit from match-day weather context).
"""

import sys
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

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
from src.weather import add_weather_features

# ---------------------------------------------------------------------------
# Step 1: Load full match history (1985-2024) for feature computation
# ---------------------------------------------------------------------------
print("=" * 65)
print("WTA Enhanced Prediction Pipeline — Weather Features Experiment")
print("=" * 65)

print("\n[1/8] Loading match data (1985-2024)...")
matches_all = load_matches(start_year=1985, end_year=2024)
print(f"  Loaded {len(matches_all):,} matches")
print(
    f"  Date range: {matches_all['tourney_date'].min().date()} "
    f"to {matches_all['tourney_date'].max().date()}"
)

# ---------------------------------------------------------------------------
# Step 2: Feature engineering pipeline (full history for accurate ELO etc.)
# ---------------------------------------------------------------------------
print("\n[2/8] Computing ELO ratings...")
matches_all = compute_elo(matches_all)

print("[3/8] Computing rolling win percentages...")
matches_all = compute_rolling_win_pct(matches_all, windows=(10, 25, 50))

print("[4/8] Computing head-to-head records...")
matches_all = compute_head_to_head(matches_all)

print("[5/8] Computing rolling serve/return statistics...")
matches_all = compute_rolling_serve_stats(matches_all)

print("[6/8] Computing momentum features...")
matches_all = compute_momentum(matches_all)

# ---------------------------------------------------------------------------
# Step 3: Add weather features (fetched only for 2015-2024 to limit API calls)
# ---------------------------------------------------------------------------
print("\n[7/8] Fetching weather features for 2015-2024 matches...")
print("      (Cached after first run — may take a few minutes initially)")

WEATHER_START_YEAR = 2015
matches_weather_subset = matches_all[
    matches_all["tourney_date"] >= pd.Timestamp(f"{WEATHER_START_YEAR}-01-01")
].copy()

print(
    f"  Fetching weather for {len(matches_weather_subset):,} matches "
    f"({WEATHER_START_YEAR}-2024)..."
)

matches_with_weather = add_weather_features(matches_weather_subset)

WEATHER_COLS = [
    "temperature_max",
    "temperature_min",
    "precipitation",
    "windspeed_max",
    "humidity_max",
]

weather_coverage = matches_with_weather[WEATHER_COLS].notna().all(axis=1).mean()
print(f"  Weather coverage (all 5 cols present): {weather_coverage:.1%}")
print(
    f"  Sample weather data:\n"
    f"{matches_with_weather[WEATHER_COLS].describe().round(2)}"
)

# ---------------------------------------------------------------------------
# Step 4: Build feature matrices
# ---------------------------------------------------------------------------
print("\n[8/8] Building feature matrices...")

# --- Baseline: standard feature matrix (all years) ---
df_all = build_feature_matrix(matches_all)
print(f"  Full feature matrix: {df_all.shape[0]:,} rows × {df_all.shape[1]-1} features")

# --- Enhanced: attach weather columns to the feature matrix ---
# build_feature_matrix resets the index and randomises p1/p2 assignment using
# a fixed seed.  We need to re-run it on the weather-enriched subset and then
# attach the weather columns (which are match-level — same for p1 and p2).

df_weather_subset = build_feature_matrix(matches_with_weather)

# Attach weather columns directly (match-level, no swap needed)
for col in WEATHER_COLS:
    df_weather_subset[col] = matches_with_weather[col].values

print(
    f"  Weather-enriched matrix: {df_weather_subset.shape[0]:,} rows × "
    f"{df_weather_subset.shape[1]-1} features"
)

# ---------------------------------------------------------------------------
# Step 5: Temporal train/test split
# ---------------------------------------------------------------------------
TEST_START = "2023-01-01"

# Baseline split (uses full history)
train_base, test_base = temporal_train_test_split(df_all, test_start_date=TEST_START)
print(f"\n  Baseline — Train: {len(train_base):,} | Test: {len(test_base):,}")

# Enhanced split (only 2015-2024 subset)
train_enh, test_enh = temporal_train_test_split(
    df_weather_subset, test_start_date=TEST_START
)
print(f"  Enhanced — Train: {len(train_enh):,} | Test: {len(test_enh):,}")

# Determine which weather rows have full coverage (for the fair comparison)
# We evaluate both models on exactly the same test rows that have weather data.
test_enh_complete = test_enh.dropna(subset=WEATHER_COLS)
print(
    f"  Enhanced test rows with full weather data: {len(test_enh_complete):,} "
    f"({len(test_enh_complete)/len(test_enh):.1%} of enhanced test set)"
)

# ---------------------------------------------------------------------------
# Step 6: Train and evaluate — BASELINE model (44 features, no weather)
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("BASELINE MODEL (44 features, no weather)")
print("=" * 65)

model_base = train_model(train_base, feature_cols=FEATURE_COLS)

# Evaluate on full test set
print("\n-- Full 2023-2024 test set --")
results_base_full = evaluate_model(model_base, test_base, feature_cols=FEATURE_COLS)

# Also evaluate baseline on the weather-covered test rows for a fair comparison
# (use the same rows as the enhanced model will be evaluated on)
# We need baseline predictions for those same matches — use the enhanced test
# subset indices mapped back to the baseline df.
# Since both feature matrices use the same random seed and chronological order
# for the overlapping period, we can align them by tourney_date and index.
# The simplest approach: re-extract baseline features for the weather test rows.

# The enhanced test rows come from matches_with_weather[2023+].
# The baseline df_all has these same matches in the same chronological order
# but starting from 1985. We align by position within the test set.
# Because build_feature_matrix uses seed 42 and processes rows in order,
# the last len(df_weather_subset) rows of df_all correspond to the same
# matches as df_weather_subset (since matches_with_weather is a subset of
# matches_all starting at 2015).

# Find the offset: how many rows of df_all precede the 2015-start subset
offset_2015 = len(matches_all) - len(matches_with_weather)
df_all_subset = df_all.iloc[offset_2015:].reset_index(drop=True)

# Now split this aligned slice using the same date boundary
_, test_base_aligned = temporal_train_test_split(
    df_all_subset, test_start_date=TEST_START
)

# Keep only rows with complete weather coverage (matching test_enh_complete)
weather_mask = test_enh[WEATHER_COLS].notna().all(axis=1).values
test_base_weather_rows = test_base_aligned[weather_mask].reset_index(drop=True)
test_enh_complete_reset = test_enh_complete.reset_index(drop=True)

print(f"\n-- Comparable subset: {len(test_base_weather_rows):,} rows with weather data --")

# Baseline on comparable subset
X_base_cmp = test_base_weather_rows[FEATURE_COLS]
y_cmp = test_base_weather_rows["target"]
y_pred_base_cmp = model_base.predict(X_base_cmp)
y_prob_base_cmp = model_base.predict_proba(X_base_cmp)[:, 1]
acc_base_cmp = accuracy_score(y_cmp, y_pred_base_cmp)
auc_base_cmp = roc_auc_score(y_cmp, y_prob_base_cmp)

print(f"  Baseline accuracy (weather-covered rows): {acc_base_cmp:.4f}")
print(f"  Baseline AUC-ROC  (weather-covered rows): {auc_base_cmp:.4f}")

# ---------------------------------------------------------------------------
# Step 7: Train and evaluate — ENHANCED model (44 + 5 weather features)
# ---------------------------------------------------------------------------
WEATHER_FEATURE_COLS = FEATURE_COLS + WEATHER_COLS

# Fill NaN weather values in training set with column medians
# (older matches in the train set won't have weather data)
train_enh_filled = train_enh.copy()
weather_medians = {}
for col in WEATHER_COLS:
    med = train_enh_filled[col].median()
    weather_medians[col] = med
    train_enh_filled[col] = train_enh_filled[col].fillna(med)

print("\n" + "=" * 65)
print("ENHANCED MODEL (44 + 5 weather features = 49 features)")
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
model_enh.fit(train_enh_filled[WEATHER_FEATURE_COLS], train_enh_filled["target"])

# Evaluate on full enhanced test set (NaN weather → filled with median)
test_enh_filled = test_enh.copy()
for col in WEATHER_COLS:
    test_enh_filled[col] = test_enh_filled[col].fillna(weather_medians[col])

X_enh_full = test_enh_filled[WEATHER_FEATURE_COLS]
y_enh_full = test_enh_filled["target"]
y_pred_enh_full = model_enh.predict(X_enh_full)
y_prob_enh_full = model_enh.predict_proba(X_enh_full)[:, 1]
acc_enh_full = accuracy_score(y_enh_full, y_pred_enh_full)
auc_enh_full = roc_auc_score(y_enh_full, y_prob_enh_full)

print(f"\n-- Full enhanced test set ({len(test_enh_filled):,} rows) --")
print(f"  Enhanced accuracy (all, weather NaN→median): {acc_enh_full:.4f}")
print(f"  Enhanced AUC-ROC  (all, weather NaN→median): {auc_enh_full:.4f}")

# Evaluate on weather-covered rows only (most meaningful comparison)
X_enh_cmp = test_enh_complete_reset[WEATHER_FEATURE_COLS]
y_enh_cmp = test_enh_complete_reset["target"]
y_pred_enh_cmp = model_enh.predict(X_enh_cmp)
y_prob_enh_cmp = model_enh.predict_proba(X_enh_cmp)[:, 1]
acc_enh_cmp = accuracy_score(y_enh_cmp, y_pred_enh_cmp)
auc_enh_cmp = roc_auc_score(y_enh_cmp, y_prob_enh_cmp)

print(f"\n-- Comparable subset: {len(test_enh_complete_reset):,} rows with actual weather data --")
print(f"  Enhanced accuracy (weather-covered rows): {acc_enh_cmp:.4f}")
print(f"  Enhanced AUC-ROC  (weather-covered rows): {auc_enh_cmp:.4f}")

# ---------------------------------------------------------------------------
# Step 8: Weather feature importances
# ---------------------------------------------------------------------------
importances = model_enh.feature_importances_
feat_imp = pd.Series(importances, index=WEATHER_FEATURE_COLS).sort_values(ascending=False)

print("\n-- Top 10 feature importances (enhanced model) --")
for feat, imp in feat_imp.head(10).items():
    marker = " <-- weather" if feat in WEATHER_COLS else ""
    print(f"  {feat:<30s} {imp:.4f}{marker}")

print("\n-- Weather feature importances --")
for col in WEATHER_COLS:
    rank = (feat_imp.index == col).argmax() + 1
    print(f"  {col:<25s} importance={feat_imp[col]:.4f}  (rank {rank}/{len(WEATHER_FEATURE_COLS)})")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("RESULTS SUMMARY")
print("=" * 65)
print(f"\n  Baseline model (44 features):")
print(f"    Full test accuracy:            {results_base_full['accuracy']:.4f} ({results_base_full['accuracy']*100:.2f}%)")
print(f"    Full test AUC-ROC:             {results_base_full['auc']:.4f}")
print(f"    Comparable subset accuracy:    {acc_base_cmp:.4f} ({acc_base_cmp*100:.2f}%)")
print(f"    Comparable subset AUC-ROC:     {auc_base_cmp:.4f}")

print(f"\n  Enhanced model (44 + 5 weather = 49 features):")
print(f"    Full test accuracy (NaN→med):  {acc_enh_full:.4f} ({acc_enh_full*100:.2f}%)")
print(f"    Full test AUC-ROC  (NaN→med):  {auc_enh_full:.4f}")
print(f"    Comparable subset accuracy:    {acc_enh_cmp:.4f} ({acc_enh_cmp*100:.2f}%)")
print(f"    Comparable subset AUC-ROC:     {auc_enh_cmp:.4f}")

delta_acc = acc_enh_cmp - acc_base_cmp
delta_auc = auc_enh_cmp - auc_base_cmp
print(f"\n  Delta (enhanced vs baseline, comparable subset):")
print(f"    Accuracy: {delta_acc:+.4f} ({delta_acc*100:+.2f} pp)")
print(f"    AUC-ROC:  {delta_auc:+.4f}")

if delta_acc > 0.002:
    verdict = "Weather features provide a MEANINGFUL improvement."
elif delta_acc > 0:
    verdict = "Weather features provide a marginal improvement."
elif delta_acc > -0.002:
    verdict = "Weather features have NO significant effect on accuracy."
else:
    verdict = "Weather features HURT accuracy — likely adding noise."

print(f"\n  Verdict: {verdict}")
print("\nDone!")
