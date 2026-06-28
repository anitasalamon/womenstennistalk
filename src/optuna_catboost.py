"""Bayesian hyperparameter tuning for CatBoost using Optuna.

Uses walk-forward temporal CV (train on years < Y, validate on year Y)
to avoid data leakage. Evaluates on the 2024 holdout after tuning.
"""

import sys
import os
import json
import warnings

sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/anita/Documents/Tennis/src")

import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

from model import FEATURE_COLS

CACHE_DIR = "/home/anita/Documents/Tennis/data/cache"
STUDY_DB = f"sqlite:///{CACHE_DIR}/optuna_catboost_study.db"
RESULTS_PATH = f"{CACHE_DIR}/optuna_catboost_results.json"

# Walk-forward temporal CV folds (expanding window)
# Train on all data before val_year, validate on val_year
TEMPORAL_FOLDS = [
    ("2019-01-01", "2020-01-01"),  # train <2019, val 2019
    ("2020-01-01", "2021-01-01"),  # train <2020, val 2020
    ("2021-01-01", "2022-01-01"),  # train <2021, val 2021
    ("2022-01-01", "2023-01-01"),  # train <2022, val 2022
    ("2023-01-01", "2024-01-01"),  # train <2023, val 2023
]

N_TRIALS = 200


def load_data():
    fm = pd.read_csv(f"{CACHE_DIR}/feature_matrix.csv")
    fm["tourney_date"] = pd.to_datetime(fm["tourney_date"])
    return fm


def temporal_cv_score(params, fm_train):
    """Run walk-forward CV and return mean AUC across folds."""
    fold_aucs = []

    for val_start, val_end in TEMPORAL_FOLDS:
        val_start_ts = pd.Timestamp(val_start)
        val_end_ts = pd.Timestamp(val_end)

        train_mask = fm_train["tourney_date"] < val_start_ts
        val_mask = (fm_train["tourney_date"] >= val_start_ts) & (
            fm_train["tourney_date"] < val_end_ts
        )

        train = fm_train[train_mask]
        val = fm_train[val_mask]

        if len(train) < 1000 or len(val) < 100:
            continue

        X_tr = train[FEATURE_COLS]
        y_tr = train["target"]
        X_val = val[FEATURE_COLS]
        y_val = val["target"]

        model = CatBoostClassifier(**params, random_seed=42, verbose=0, thread_count=-1)
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_val)[:, 1]
        fold_aucs.append(roc_auc_score(y_val, prob))

    return np.mean(fold_aucs) if fold_aucs else 0.0


def objective(trial, fm_train):
    """Optuna objective: suggest params, evaluate via temporal CV."""
    bootstrap_type = trial.suggest_categorical(
        "bootstrap_type", ["Bayesian", "Bernoulli"]
    )

    params = {
        "iterations": trial.suggest_int("iterations", 300, 1200, step=100),
        "depth": trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        "border_count": trial.suggest_int("border_count", 32, 255),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
        "random_strength": trial.suggest_float("random_strength", 0.0, 10.0),
        "bootstrap_type": bootstrap_type,
    }

    if bootstrap_type == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float(
            "bagging_temperature", 0.0, 5.0
        )
    else:
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)

    cv_auc = temporal_cv_score(params, fm_train)
    return cv_auc


def main():
    print("=" * 72)
    print("OPTUNA CATBOOST HYPERPARAMETER TUNING")
    print("=" * 72)

    print("\nLoading data...")
    fm = load_data()

    # Split: tuning pool (pre-2024) and final holdout (2024)
    fm_train = fm[fm["tourney_date"] < pd.Timestamp("2024-01-01")].copy()
    fm_test = fm[fm["tourney_date"] >= pd.Timestamp("2024-01-01")].copy()
    print(f"Tuning pool: {len(fm_train):,} matches (pre-2024)")
    print(f"Final holdout: {len(fm_test):,} matches (2024)")
    print(f"Walk-forward CV: {len(TEMPORAL_FOLDS)} folds (2019-2023)")

    # Create study
    study = optuna.create_study(
        direction="maximize",
        storage=STUDY_DB,
        study_name="catboost_wta_v1",
        load_if_exists=True,
    )

    n_existing = len(study.trials)
    n_remaining = max(0, N_TRIALS - n_existing)

    if n_existing > 0:
        print(f"\nResuming study: {n_existing} trials already completed")
        print(f"  Best so far: AUC={study.best_value:.4f}")

    if n_remaining > 0:
        print(f"\nRunning {n_remaining} trials...")
        study.optimize(
            lambda trial: objective(trial, fm_train),
            n_trials=n_remaining,
            show_progress_bar=True,
        )

    # Results
    print("\n" + "=" * 72)
    print("TUNING RESULTS")
    print("=" * 72)
    print(f"Total trials: {len(study.trials)}")
    print(f"Best CV AUC: {study.best_value:.4f}")
    print(f"Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    # Top 5 trials
    print("\nTop 5 trials:")
    trials_sorted = sorted(study.trials, key=lambda t: t.value or 0, reverse=True)
    for i, t in enumerate(trials_sorted[:5]):
        print(f"  #{i+1}: AUC={t.value:.4f} (trial {t.number})")

    # Parameter importance
    try:
        importances = optuna.importance.get_param_importances(study)
        print("\nParameter importance:")
        for param, imp in importances.items():
            print(f"  {param:25s}: {imp:.4f}")
    except Exception:
        pass

    # Final evaluation: train best params on full pre-2024, test on 2024
    print("\n" + "=" * 72)
    print("FINAL EVALUATION ON 2024 HOLDOUT")
    print("=" * 72)

    best_params = study.best_params.copy()
    # Remove bootstrap-conditional params not needed
    final_params = {k: v for k, v in best_params.items()}

    print("\nTraining CatBoost with best params on full pre-2024 data...")
    best_model = CatBoostClassifier(
        **final_params, random_seed=42, verbose=0, thread_count=-1
    )
    best_model.fit(fm_train[FEATURE_COLS], fm_train["target"])

    # Evaluate
    y_test = fm_test["target"]
    y_pred = best_model.predict(fm_test[FEATURE_COLS]).astype(int)
    y_prob = best_model.predict_proba(fm_test[FEATURE_COLS])[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\nTuned CatBoost:    Acc={acc:.4f}, AUC={auc:.4f}")
    print(f"Baseline CatBoost: Acc=0.6657, AUC=0.7282")
    print(f"  Improvement:     {(acc - 0.6657) * 100:+.2f} pp accuracy, "
          f"{(auc - 0.7282):+.4f} AUC")

    # Also train/eval default CatBoost for direct comparison
    print("\nRe-training baseline for direct comparison...")
    baseline = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05, random_seed=42,
        verbose=0, thread_count=-1,
    )
    baseline.fit(fm_train[FEATURE_COLS], fm_train["target"])
    bl_pred = baseline.predict(fm_test[FEATURE_COLS]).astype(int)
    bl_prob = baseline.predict_proba(fm_test[FEATURE_COLS])[:, 1]
    bl_acc = accuracy_score(y_test, bl_pred)
    bl_auc = roc_auc_score(y_test, bl_prob)
    print(f"Baseline (retrained): Acc={bl_acc:.4f}, AUC={bl_auc:.4f}")

    # Save results
    results = {
        "best_cv_auc": study.best_value,
        "best_params": best_params,
        "holdout_accuracy": acc,
        "holdout_auc": auc,
        "baseline_accuracy": bl_acc,
        "baseline_auc": bl_auc,
        "n_trials": len(study.trials),
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_PATH}")
    print("DONE.")


if __name__ == "__main__":
    main()
