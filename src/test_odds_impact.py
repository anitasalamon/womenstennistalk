"""Quick test: do betting odds features improve CatBoost accuracy?"""

import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/anita/Documents/Tennis/src")

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from model import FEATURE_COLS
from odds_integration import ODDS_FEATURE_COLS

CACHE_DIR = "/home/anita/Documents/Tennis/data/cache"

# Load augmented feature matrix
fm = pd.read_csv(f"{CACHE_DIR}/feature_matrix_with_odds.csv")
fm["tourney_date"] = pd.to_datetime(fm["tourney_date"])

mask = fm["tourney_date"] < pd.Timestamp("2024-01-01")
train = fm[mask]
test = fm[~mask]

y_train = train["target"]
y_test = test["target"]

FEAT_44 = list(FEATURE_COLS)
FEAT_50 = FEAT_44 + ODDS_FEATURE_COLS

print("=" * 72)
print("ODDS FEATURE IMPACT TEST")
print("=" * 72)

# Test coverage in train/test
for name, df in [("Train", train), ("Test", test)]:
    has = df["implied_prob_diff_b365"].notna().sum()
    print(f"{name}: {has}/{len(df)} rows with odds ({has/len(df)*100:.1f}%)")

# Baseline: CatBoost 44 features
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

# With odds: CatBoost 50 features
print("\n--- CatBoost + odds (50 features) ---")
cb2 = CatBoostClassifier(
    iterations=500, depth=6, learning_rate=0.05, random_seed=42,
    verbose=0, thread_count=-1,
)
cb2.fit(train[FEAT_50], y_train)
pred2 = cb2.predict(test[FEAT_50]).astype(int)
prob2 = cb2.predict_proba(test[FEAT_50])[:, 1]
acc2 = accuracy_score(y_test, pred2)
auc2 = roc_auc_score(y_test, prob2)
print(f"Acc={acc2:.4f}, AUC={auc2:.4f}")
print(f"  vs baseline: {(acc2-acc)*100:+.2f} pp accuracy, {(auc2-auc):+.4f} AUC")

# Check: on the subset where odds ARE available
has_odds = test["implied_prob_diff_b365"].notna()
print(f"\n--- On matches WITH odds ({has_odds.sum()}/{len(test)}) ---")

pred_sub = cb.predict(test.loc[has_odds, FEAT_44]).astype(int)
prob_sub = cb.predict_proba(test.loc[has_odds, FEAT_44])[:, 1]
acc_sub = accuracy_score(y_test[has_odds], pred_sub)
auc_sub = roc_auc_score(y_test[has_odds], prob_sub)
print(f"Without odds: Acc={acc_sub:.4f}, AUC={auc_sub:.4f}")

pred_sub2 = cb2.predict(test.loc[has_odds, FEAT_50]).astype(int)
prob_sub2 = cb2.predict_proba(test.loc[has_odds, FEAT_50])[:, 1]
acc_sub2 = accuracy_score(y_test[has_odds], pred_sub2)
auc_sub2 = roc_auc_score(y_test[has_odds], prob_sub2)
print(f"With odds:    Acc={acc_sub2:.4f}, AUC={auc_sub2:.4f}")
print(f"  vs baseline: {(acc_sub2-acc_sub)*100:+.2f} pp accuracy, {(auc_sub2-auc_sub):+.4f} AUC")

# Feature importance of odds features
importances = cb2.get_feature_importance()
feat_imp = pd.Series(importances, index=FEAT_50).sort_values(ascending=False)
print(f"\n--- Top 15 features (50-feature model) ---")
for feat, imp in feat_imp.head(15).items():
    marker = " <-- ODDS" if feat in ODDS_FEATURE_COLS else ""
    print(f"  {feat:35s}: {imp:.2f}{marker}")

# Odds-only model (as sanity check: how good are odds alone?)
print(f"\n--- Odds-only baseline (just implied prob diff) ---")
odds_only = test[has_odds][["implied_prob_diff_b365"]].copy()
odds_pred = (odds_only["implied_prob_diff_b365"] > 0).astype(int)
odds_acc = accuracy_score(y_test[has_odds], odds_pred)
print(f"Picking p1 when B365 favors p1: Acc={odds_acc:.4f} (on {has_odds.sum()} matches)")

print("\nDONE.")
