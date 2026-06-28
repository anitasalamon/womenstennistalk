# WomensTennisTalk 🎾

A machine-learning system that predicts professional women's (WTA) tennis match outcomes, trained on 40+ seasons of historical data. A gradient-boosted classifier (**CatBoost**) reaches **~67% accuracy / 0.738 AUC-ROC** on a fully held-out, out-of-sample season.

The project also powers **@WomensTennisTalk** on X, which publishes data-driven match predictions and statistics.

---

## Why this project is interesting (the ML, not the tennis)

- **No data leakage.** Every feature is computed strictly from information available *before* each match — feature functions iterate chronologically and record values *before* updating their accumulators.
- **Honest validation.** The train/test split is **temporal** (train on the past, test on a later, unseen season), so reported accuracy reflects real forecasting rather than memorization.
- **No label leakage.** Players are randomly assigned to `p1`/`p2` per match, so the model can't shortcut by learning "player 1 usually wins."
- **55 engineered features** spanning skill, form, fatigue, surface, and matchup history.
- **Hyperparameter tuning** with Optuna.

## How it works

```
Sackmann CSVs ──► data_loader ──► feature pipeline ──► build_feature_matrix ──► CatBoost ──► evaluation
                                  (ELO → rolling form → H2H → serve/return
                                   → momentum → advanced score → IBM-style)
```

Match data flows through a sequential feature pipeline (each stage depends on columns added by the previous one), is assembled into a model-ready matrix with the randomized player-assignment step, and is trained with a strict temporal split.

## Features (55)

| Group | Examples |
|-------|----------|
| **Skill / rating** | overall & surface-specific **ELO** (dynamic K), ELO-derived win probability |
| **Form** | rolling win% over last 10 / 25 / 50, win streaks, ranking momentum |
| **Head-to-head** | overall and surface-specific H2H |
| **Serve / return** | rolling ace%, double-fault%, 1st/2nd-serve win%, break points saved |
| **Momentum / fatigue** | days rest, matches in last 30 days, games in last 7/14 days, three-set load |
| **Advanced (score-parsed)** | dominance score, tiebreak win%, comeback rate, ELO slope, venue win% |
| **Context** | surface, round, tournament level, indoor flag, seed differential |

The authoritative list lives in `FEATURE_COLS` in [`src/model.py`](src/model.py).

## Model & results

- **CatBoost** classifier — 500 iterations, depth 6, learning rate 0.05
- Trained on WTA matches from **1985–present** (~750k matches in the source database)
- **~67% accuracy / 0.738 AUC-ROC** on the held-out test season (temporal, out-of-sample)

![Feature importance](feature_importance.png)
![Prediction accuracy by year](yearly_accuracy.png)

## Quickstart

```bash
# 1. Clone
git clone git@github.com:anitasalamon/womenstennistalk.git
cd womenstennistalk

# 2. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Get the match data (Jeff Sackmann's WTA dataset, CC BY-NC-SA 4.0)
git clone https://github.com/JeffSackmann/tennis_wta.git data

# 4. Build the local SQLite database from the CSVs
python build_db.py

# 5. Train + evaluate the model
python run_pipeline.py

# 6. Predict a specific matchup
python predict_miami.py --matchup "Sabalenka" "Gauff"
```

> Scraping the current season (`scrape_2025_matches.py`, `social/update.py`) requires a Firecrawl API key: `export FIRECRAWL_API_KEY=...`

## Project structure

```
src/                  Core ML code
  model.py            Feature list, CatBoost training, evaluation, plots
  features.py         ELO, rolling form, H2H, serve/return, momentum + feature matrix
  advanced_features.py, ibm_features.py, ...   additional feature groups
  optuna_catboost.py  Hyperparameter search
  rankings.py         WTA official / live / Race ranking systems
build_db.py           Build tennis.db (SQLite) from CSVs
run_pipeline.py       End-to-end: load → features → train → evaluate
predict_miami.py      Predict matchups / simulate a tournament draw
social/               WomensTennisTalk content engine (stats, post cards, live updates)
notebooks/            Exploratory analysis
```

## Data & attribution

Match data is from **[Jeff Sackmann's `tennis_wta`](https://github.com/JeffSackmann/tennis_wta)**, licensed CC BY-NC-SA 4.0. This repository contains only code — the dataset is not redistributed here.
