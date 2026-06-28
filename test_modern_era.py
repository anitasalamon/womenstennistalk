"""Test whether restricting training data to the modern era (where serve stats
are available) improves model accuracy over the full 1985-2024 baseline.

Variants tested
---------------
  Baseline   : reported result from run_pipeline.py — 66.5% acc / 2023-2024 holdout
  Variant A  : train on 2005-2022, test on 2023-2024
  Variant B  : train on 2010-2022, test on 2023-2024  (even better serve coverage)

For each variant we also try three XGBoost hyperparameter configs:
  cfg-1  : default (same as run_pipeline.py baseline)
  cfg-2  : shallower trees, more estimators
  cfg-3  : deeper trees, lower learning rate

Usage:  .venv/bin/python test_modern_era.py
"""

import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/anita/Documents/Tennis")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

from src.data_loader import load_matches
from src.features import (
    build_feature_matrix,
    compute_elo,
    compute_head_to_head,
    compute_momentum,
    compute_rolling_serve_stats,
    compute_rolling_win_pct,
)
from src.model import FEATURE_COLS

# ---------------------------------------------------------------------------
# Hyperparameter configurations to try
# ---------------------------------------------------------------------------

HPARAM_CONFIGS = {
    "cfg-1 (baseline params)": dict(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
    ),
    "cfg-2 (shallow / more trees)": dict(
        n_estimators=800,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=10,
    ),
    "cfg-3 (deep / slow LR)": dict(
        n_estimators=600,
        max_depth=8,
        learning_rate=0.02,
        subsample=0.7,
        colsample_bytree=0.9,
        min_child_weight=3,
    ),
}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _sep(char="=", width=70):
    print(char * width)


def _run_feature_pipeline(matches):
    """Run the full feature pipeline in the canonical order."""
    matches = compute_elo(matches)
    matches = compute_rolling_win_pct(matches, windows=(10, 25, 50))
    matches = compute_head_to_head(matches)
    matches = compute_rolling_serve_stats(matches)
    matches = compute_momentum(matches)
    df = build_feature_matrix(matches)
    return df


def _serve_stat_coverage(matches):
    """Return fraction of rows that have at least one serve stat populated."""
    serve_cols = ["w_svpt", "w_ace", "w_1stIn"]
    present = [c for c in serve_cols if c in matches.columns]
    if not present:
        return 0.0
    has_stat = matches[present[0]].notna()
    for c in present[1:]:
        has_stat = has_stat | matches[c].notna()
    return has_stat.mean()


def _train_and_eval(train_df, test_df, hparam_name, hparams):
    """Train an XGBoost model and return accuracy + AUC on test_df."""
    X_train = train_df[FEATURE_COLS]
    y_train = train_df["target"]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df["target"]

    model = XGBClassifier(
        **hparams,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    return acc, auc, model


def _print_results_table(results):
    """Pretty-print a results table.

    results : list of dicts with keys:
        variant, hparam, train_start, train_size, test_size, accuracy, auc
    """
    _sep()
    header = (
        f"{'Variant':<22} {'HParams':<28} "
        f"{'Train start':>11} {'N-train':>8} {'N-test':>7} "
        f"{'Accuracy':>9} {'AUC-ROC':>9}"
    )
    print(header)
    _sep("-")
    for r in results:
        delta_acc = r["accuracy"] - 0.665
        delta_auc = r["auc"] - r.get("baseline_auc", r["auc"])
        sign_acc = "+" if delta_acc >= 0 else ""
        print(
            f"{r['variant']:<22} {r['hparam']:<28} "
            f"{r['train_start']:>11} {r['train_size']:>8,} {r['test_size']:>7,} "
            f"{r['accuracy']:>8.4f} ({sign_acc}{delta_acc:+.4f})  "
            f"{r['auc']:>8.4f}"
        )
    _sep()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    _sep()
    print("WTA Match Prediction — Modern Era Training Experiment")
    print("Baseline: 1985-2024 full training, 66.5% accuracy (reported)")
    _sep()

    # -----------------------------------------------------------------------
    # 1. Data loading and serve-stat coverage diagnostics
    # -----------------------------------------------------------------------
    print("\n[1/4] Loading match data and checking serve-stat coverage...")

    # Load the broadest window needed (2005-2024) once.
    # We deliberately start at 2005 so ELO / rolling features "warm up" from
    # that point (players entering the dataset earlier are cold-started at
    # Elo=1500 regardless). For Variant B we reload starting at 2010.

    t0 = time.time()
    matches_2005 = load_matches(start_year=2005, end_year=2024)
    print(f"  2005-2024 — {len(matches_2005):,} matches loaded in {time.time()-t0:.1f}s")

    # Per-year serve-stat coverage summary
    matches_2005["year"] = matches_2005["tourney_date"].dt.year
    yearly_cov = (
        matches_2005.groupby("year")
        .apply(lambda g: _serve_stat_coverage(g))
        .reset_index(name="serve_coverage")
    )
    print("\n  Serve-stat coverage by year (2005-2024):")
    print(f"  {'Year':>5}  {'Coverage':>10}")
    for _, row in yearly_cov.iterrows():
        bar = "#" * int(row["serve_coverage"] * 30)
        print(f"  {int(row['year']):>5}  {row['serve_coverage']:>9.1%}  {bar}")

    # Also load 2010-2024 slice separately for Variant B
    t0 = time.time()
    matches_2010 = load_matches(start_year=2010, end_year=2024)
    print(f"\n  2010-2024 — {len(matches_2010):,} matches loaded in {time.time()-t0:.1f}s")

    # -----------------------------------------------------------------------
    # 2. Full feature pipeline
    # -----------------------------------------------------------------------
    print("\n[2/4] Running feature pipelines (this takes a few minutes)...")

    print("  Computing features for 2005-2024 dataset...")
    t0 = time.time()
    df_2005 = _run_feature_pipeline(matches_2005)
    print(f"  Done in {time.time()-t0:.1f}s  —  {len(df_2005):,} feature rows")

    print("  Computing features for 2010-2024 dataset...")
    t0 = time.time()
    df_2010 = _run_feature_pipeline(matches_2010)
    print(f"  Done in {time.time()-t0:.1f}s  —  {len(df_2010):,} feature rows")

    # -----------------------------------------------------------------------
    # 3. Temporal splits
    # -----------------------------------------------------------------------
    print("\n[3/4] Splitting data (train ≤ 2022, test = 2023-2024)...")

    test_cutoff = pd.Timestamp("2023-01-01")

    # Variant A: train 2005-2022, test 2023-2024
    train_A = df_2005[df_2005["tourney_date"] < test_cutoff].copy()
    test_A  = df_2005[df_2005["tourney_date"] >= test_cutoff].copy()
    print(f"  Variant A (2005-2022 train): {len(train_A):,} train  /  {len(test_A):,} test")

    # Variant B: train 2010-2022, test 2023-2024
    train_B = df_2010[df_2010["tourney_date"] < test_cutoff].copy()
    test_B  = df_2010[df_2010["tourney_date"] >= test_cutoff].copy()
    print(f"  Variant B (2010-2022 train): {len(train_B):,} train  /  {len(test_B):,} test")

    # Sanity-check: fraction of serve-stat features that are NaN in training sets
    serve_feat_cols = [c for c in FEATURE_COLS if any(s in c for s in [
        "ace_rate", "df_rate", "first_serve", "first_srv", "second_srv", "bp_saved"
    ])]
    nan_A = train_A[serve_feat_cols].isna().mean().mean()
    nan_B = train_B[serve_feat_cols].isna().mean().mean()
    print(f"\n  NaN rate in serve-stat features (training):")
    print(f"    Variant A (2005+): {nan_A:.1%}")
    print(f"    Variant B (2010+): {nan_B:.1%}")

    # -----------------------------------------------------------------------
    # 4. Train and evaluate all variant × hparam combinations
    # -----------------------------------------------------------------------
    print("\n[4/4] Training and evaluating models...")

    results = []
    best_acc = 0.665   # known baseline to beat
    best_summary = None

    experiments = [
        ("Variant A", "2005", 2005, train_A, test_A),
        ("Variant B", "2010", 2010, train_B, test_B),
    ]

    for variant_name, train_start_str, train_start_yr, train_df, test_df in experiments:
        _sep("-")
        print(f"\n  {variant_name} (train from {train_start_yr})")
        for cfg_name, hparams in HPARAM_CONFIGS.items():
            t0 = time.time()
            acc, auc, model = _train_and_eval(train_df, test_df, cfg_name, hparams)
            elapsed = time.time() - t0
            print(
                f"    {cfg_name:<30}  acc={acc:.4f}  auc={auc:.4f}  "
                f"({elapsed:.1f}s)"
            )
            row = {
                "variant": variant_name,
                "hparam": cfg_name,
                "train_start": train_start_str,
                "train_size": len(train_df),
                "test_size": len(test_df),
                "accuracy": acc,
                "auc": auc,
            }
            results.append(row)
            if acc > best_acc:
                best_acc = acc
                best_summary = row

    # -----------------------------------------------------------------------
    # 5. Summary table
    # -----------------------------------------------------------------------
    print("\n\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"  Baseline (1985-2024, cfg-1):  accuracy=0.6650  (reported)  auc=N/A")
    print(f"  Delta column shows improvement over 0.6650 baseline\n")

    _print_results_table(results)

    # Best-per-variant summary
    _sep()
    print("BEST RESULT PER VARIANT")
    _sep("-")
    for variant_name in ["Variant A", "Variant B"]:
        subset = [r for r in results if r["variant"] == variant_name]
        best = max(subset, key=lambda r: r["accuracy"])
        delta = best["accuracy"] - 0.665
        sign = "+" if delta >= 0 else ""
        print(
            f"  {variant_name}: acc={best['accuracy']:.4f} ({sign}{delta:+.4f} vs baseline)  "
            f"auc={best['auc']:.4f}  [{best['hparam']}]"
        )

    if best_summary:
        overall_delta = best_summary["accuracy"] - 0.665
        sign = "+" if overall_delta >= 0 else ""
        print(f"\n  Overall best: {best_summary['variant']} / {best_summary['hparam']}")
        print(
            f"    acc={best_summary['accuracy']:.4f} ({sign}{overall_delta:+.4f} vs baseline)"
            f"  auc={best_summary['auc']:.4f}"
        )
    else:
        print("\n  No variant beat the 0.6650 baseline.")

    _sep()
    print("INTERPRETATION")
    _sep("-")
    print(
        "  A positive delta means restricting to modern-era data helped the model\n"
        "  utilise serve stats more effectively (less NaN fill dilution).\n"
        "  A negative delta means the older data — despite lacking serve stats —\n"
        "  provided useful ELO / H2H / win-pct signal that outweighed the noise.\n"
        "\n"
        "  Key trade-off: modern training windows give cleaner serve features\n"
        "  but fewer training samples and shorter ELO warm-up histories."
    )
    _sep()


if __name__ == "__main__":
    main()
