"""Train and evaluate CatBoost model with proper temporal validation."""

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns


FEATURE_COLS = [
    # ELO
    "elo_diff", "surface_elo_diff",
    "p1_elo", "p2_elo",
    "p1_surface_elo", "p2_surface_elo",
    # Rolling win percentage
    "win_pct_diff_10", "win_pct_diff_25", "win_pct_diff_50",
    # Head-to-head
    "h2h_diff",
    # Ranking
    "rank_diff", "rank_pts_diff",
    # Player attributes
    "age_diff", "height_diff",
    # Match context
    "surface", "round", "tourney_level",
    # Serve / return statistics (rolling 20-match averages)
    "p1_ace_rate", "p2_ace_rate", "ace_rate_diff",
    "p1_df_rate", "p2_df_rate", "df_rate_diff",
    "p1_first_serve_pct", "p2_first_serve_pct", "first_serve_pct_diff",
    "p1_first_srv_win_pct", "p2_first_srv_win_pct", "first_srv_win_pct_diff",
    "p1_second_srv_win_pct", "p2_second_srv_win_pct", "second_srv_win_pct_diff",
    "p1_bp_saved_pct", "p2_bp_saved_pct", "bp_saved_pct_diff",
    # Momentum
    "p1_days_rest", "p2_days_rest", "days_rest_diff",
    "p1_win_streak", "p2_win_streak", "win_streak_diff",
    "p1_matches_last30", "p2_matches_last30", "matches_last30_diff",
    # Advanced: score-based
    "dominance_score_diff",
    "decisive_set_win_pct_diff",
    "tiebreak_win_pct_diff",
    "comeback_rate_diff",
    "retirement_rate_diff",
    # Advanced: career trajectory
    "elo_slope_diff",
    "rank_momentum_diff",
    # Advanced: fatigue
    "games_last7d_diff",
    "games_last14d_diff",
    "three_set_pct_last10_diff",
    # Advanced: venue
    "venue_win_pct_diff",
    # IBM-inspired
    "elo_prob_diff",
    "surface_h2h_diff",
    "is_indoor",
    "tourney_dominance_diff",
    "tourney_opp_quality_diff",
    "seed_diff",
]


def temporal_train_test_split(df, test_start_date="2023-01-01"):
    """Split data chronologically — train on everything before test_start_date.

    This is the critical fix for data leakage: never train on future matches.
    """
    mask = df["tourney_date"] < pd.Timestamp(test_start_date)
    train = df[mask].copy()
    test = df[~mask].copy()
    return train, test


def train_model(train_df, feature_cols=FEATURE_COLS):
    """Train a CatBoost classifier."""
    X = train_df[feature_cols]
    y = train_df["target"]

    model = CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        random_seed=42,
        verbose=0,
        thread_count=-1,
    )
    model.fit(X, y)
    return model


def evaluate_model(model, test_df, feature_cols=FEATURE_COLS):
    """Evaluate model on test set and print results."""
    X = test_df[feature_cols]
    y = test_df["target"]

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_prob)

    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test AUC-ROC:  {auc:.4f}")
    print(f"Test samples:  {len(y)}")
    print()
    print(classification_report(y, y_pred, target_names=["Player 2 wins", "Player 1 wins"]))

    return {"accuracy": acc, "auc": auc, "y_true": y, "y_pred": y_pred, "y_prob": y_prob}


def plot_feature_importance(model, feature_cols=FEATURE_COLS, top_n=15):
    """Plot top feature importances."""
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=True)
    feat_imp = feat_imp.tail(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    feat_imp.plot(kind="barh", ax=ax, color="#5B8C5A")
    ax.set_title("Feature Importance (CatBoost)", fontsize=14)
    ax.set_xlabel("Importance")
    plt.tight_layout()
    return fig


def plot_yearly_accuracy(model, test_df, feature_cols=FEATURE_COLS):
    """Plot accuracy by year in the test set."""
    test_df = test_df.copy()
    test_df["year"] = test_df["tourney_date"].dt.year
    test_df["correct"] = (model.predict(test_df[feature_cols]) == test_df["target"])

    yearly = test_df.groupby("year")["correct"].mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    yearly.plot(kind="bar", ax=ax, color="#5B8C5A", edgecolor="white")
    ax.set_title("Prediction Accuracy by Year", fontsize=14)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.5, 1.0)
    ax.axhline(y=yearly.mean(), color="red", linestyle="--", label=f"Mean: {yearly.mean():.3f}")
    ax.legend()
    plt.tight_layout()
    return fig
