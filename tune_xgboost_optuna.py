"""
XGBoost hyperparameter tuning with Optuna (TPE) on the GPU.

Protocol (leak-free):
  - Train on TRAIN (2023-24), early-stop and score on VALIDATION (2025).
  - The TEST set (2026) is never loaded here. It is used once, in the final script.
  - Features are fixed (stage 3 + Elo warm-up). Only model settings are tuned.

Steps:
  1. Search: Optuna tries settings; each trial = mean validation log loss over SEEDS.
     The first trial is the current (untuned) settings, so the result can't be worse.
  2. Re-run: the top TOP_K trials (plus the untuned settings) are re-scored with
     RERUN_SEEDS (new seeds) to remove the luck of the search.
  3. Pick: the best re-run mean. If other candidates (including the untuned
     settings) are within TIE_TOL of it, the simplest one is chosen: shallowest
     trees, then fewest trees, then largest min_child_weight. If the untuned
     settings are among the ties, they are kept (tuning gave no real gain).
  4. Save: best settings + tree count to JSON, all trials and re-runs to CSV.

Usage:
  python tune_xgboost_optuna.py        # full run (N_TRIALS in total)
  python tune_xgboost_optuna.py 10     # quick check with 10 trials in total

The study is saved in a SQLite file and resumes where it left off. Change
STUDY_NAME (or delete the .db file) whenever the CSVs or the search space change,
otherwise old trials are mixed with new ones.
"""

import json
import sys
import warnings
from datetime import datetime

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier

from features import get_X_y, load

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
STAGE        = 3
SEEDS        = [1, 2, 3]               # seeds averaged in every search trial
RERUN_SEEDS  = [11, 12, 13, 14, 15]    # new seeds for re-scoring the top trials
N_TRIALS     = int(sys.argv[1]) if len(sys.argv) > 1 else 100   # total trials in the study
TOP_K        = 10                      # how many top trials to re-run
TIE_TOL      = 0.0002                  # re-run log loss within this of the best = tie (~ seed spread)
MAX_TREES    = 5000                    # upper limit; early stopping picks the real count
EARLY_STOP   = 50
STUDY_NAME   = f"xgb_stage{STAGE}_warmup_v1"   # bump the version when data/space changes
SAMPLER_SEED = 42

DEVICE = dict(device="cuda", tree_method="hist")   # all tuning runs on the GPU

# The current settings in XGBoost.py (the untuned reference)
UNTUNED = dict(max_depth=4, min_child_weight=5.0, subsample=0.8,
               colsample_bytree=0.8, reg_lambda=1.0, learning_rate=0.05)

# Only silence the known, harmless warning about pandas data being on the CPU
# while the model is on the GPU (prediction copies the data; results are correct).
warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix.*")

# ----------------------------------------------------------------------------
# Data (train + validation only) and sanity checks
# ----------------------------------------------------------------------------
X_train, y_train = get_X_y(load("train"), stage=STAGE)
X_val,   y_val   = get_X_y(load("validation"), stage=STAGE)

assert len(X_train) == 35905 and len(X_val) == 17870, \
    f"Unexpected row counts {len(X_train)}/{len(X_val)}: regenerate the CSVs?"
assert X_train.shape[1] == 30, f"Expected 30 stage-3 features, got {X_train.shape[1]}"
assert list(X_train.columns) == list(X_val.columns)
assert not y_train.isna().any() and not y_val.isna().any(), "Missing labels"
assert not X_train.isna().any().any() and not X_val.isna().any().any(), \
    "Missing feature values: check DATA_CSV_GENERATOR.py"

print(f"Stage {STAGE}: {X_train.shape[1]} features | train {len(X_train)} | val {len(X_val)} | device {DEVICE['device']}")


# ----------------------------------------------------------------------------
# Training and scoring
# ----------------------------------------------------------------------------
def fit_once(params, seed):
    """Train one model on TRAIN with early stopping on VALIDATION; return its scores."""
    model = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                          n_estimators=MAX_TREES, early_stopping_rounds=EARLY_STOP,
                          random_state=seed, **DEVICE, **params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    p = model.predict_proba(X_val)[:, 1]      # uses the best iteration automatically
    trees = model.best_iteration + 1
    return {"logloss": log_loss(y_val, p), "acc": accuracy_score(y_val, p >= 0.5),
            "auc": roc_auc_score(y_val, p), "brier": brier_score_loss(y_val, p),
            "trees": trees, "hit_cap": trees >= MAX_TREES - EARLY_STOP}


def score(params, seeds):
    """Mean (and spread) of the scores over several seeds."""
    runs = [fit_once(params, s) for s in seeds]
    losses = [r["logloss"] for r in runs]
    return {"val_logloss": float(np.mean(losses)), "logloss_std": float(np.std(losses)),
            "val_acc": float(np.mean([r["acc"] for r in runs])),
            "val_auc": float(np.mean([r["auc"] for r in runs])),
            "val_brier": float(np.mean([r["brier"] for r in runs])),
            "trees": float(np.mean([r["trees"] for r in runs])),
            "hit_cap": any(r["hit_cap"] for r in runs)}


# ----------------------------------------------------------------------------
# Search space and objective
# ----------------------------------------------------------------------------
def suggest(trial):
    return dict(
        max_depth        = trial.suggest_int("max_depth", 2, 6),
        min_child_weight = trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
        subsample        = trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda       = trial.suggest_float("reg_lambda", 0.01, 20.0, log=True),
        learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
    )


def objective(trial):
    result = score(suggest(trial), SEEDS)
    for k, v in result.items():
        trial.set_user_attr(k, v)
    if result["hit_cap"]:
        print(f"  [note] trial {trial.number} hit the {MAX_TREES}-tree limit")
    return result["val_logloss"]


# ----------------------------------------------------------------------------
# 1. Search
# ----------------------------------------------------------------------------
study = optuna.create_study(
    study_name=STUDY_NAME,
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=SAMPLER_SEED, multivariate=True),
    storage=f"sqlite:///{STUDY_NAME}.db",
    load_if_exists=True,
)
if len(study.trials) == 0:
    study.enqueue_trial(UNTUNED)      # trial 0 = current settings

done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
remaining = max(0, N_TRIALS - done)
print(f"Study '{STUDY_NAME}': {done} trials already done, running {remaining} more (target {N_TRIALS})\n")
if remaining:
    study.optimize(objective, n_trials=remaining)

complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
trials_df = study.trials_dataframe()
trials_df.to_csv(f"tuning_trials_stage{STAGE}.csv", index=False)

# ----------------------------------------------------------------------------
# 2. Re-run the top trials (and the untuned settings) with new seeds
# ----------------------------------------------------------------------------
top = sorted(complete, key=lambda t: t.value)[:TOP_K]
candidates = [("untuned", UNTUNED)] + [(f"trial {t.number}", t.params) for t in top]

print(f"\nRe-running the untuned settings and the top {len(top)} trials with seeds {RERUN_SEEDS}...")
rows = []
for name, params in candidates:
    r = score(params, RERUN_SEEDS)
    rows.append({"candidate": name, **params, **r})
    print(f"  {name:10} rerun logloss {r['val_logloss']:.5f} (±{r['logloss_std']:.5f})  "
          f"acc {r['val_acc']:.4f}  trees {r['trees']:.0f}")

rerun = pd.DataFrame(rows).sort_values("val_logloss").reset_index(drop=True)
rerun.to_csv(f"tuning_rerun_stage{STAGE}.csv", index=False)

# ----------------------------------------------------------------------------
# 3. Pick: best re-run mean; among near-ties (untuned included), the simplest model
# ----------------------------------------------------------------------------
ref = rerun[rerun.candidate == "untuned"].iloc[0]
pool = rerun[rerun.candidate != "trial 0"]      # trial 0 is a duplicate of "untuned"
best_loss = pool.val_logloss.min()
ties = pool[pool.val_logloss <= best_loss + TIE_TOL]
if (ties.candidate == "untuned").any():
    chosen = ref                                 # no tuned setting is clearly better
else:
    chosen = ties.sort_values(["max_depth", "trees", "min_child_weight", "val_logloss"],
                              ascending=[True, True, False, True]).iloc[0]

param_names = list(UNTUNED)
best_params = {k: (int(chosen[k]) if k == "max_depth" else float(chosen[k])) for k in param_names}
n_trees = int(round(chosen["trees"]))

# ----------------------------------------------------------------------------
# 4. Save and report
# ----------------------------------------------------------------------------
summary = {
    "study_name": STUDY_NAME,
    "created": datetime.now().isoformat(timespec="seconds"),
    "stage": STAGE,
    "device": DEVICE["device"],
    "n_trials": len(complete),
    "chosen_candidate": chosen["candidate"],
    "params": best_params,
    "n_trees": n_trees,               # use this for the final refit on train + validation
    "rerun_seeds": RERUN_SEEDS,
    "tuned_validation": {k: float(chosen[k]) for k in
                         ["val_logloss", "logloss_std", "val_acc", "val_auc", "val_brier"]},
    "untuned_validation": {k: float(ref[k]) for k in
                           ["val_logloss", "logloss_std", "val_acc", "val_auc", "val_brier"]},
}
with open(f"best_params_stage{STAGE}.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n================ RE-RUN RESULTS (validation, new seeds) ================")
print(rerun[["candidate", *param_names, "val_logloss", "logloss_std", "val_acc", "val_auc", "trees"]]
      .round(5).to_string(index=False))

print("\n================ CHOSEN ================")
print(f"Best re-run log loss {best_loss:.5f}; {len(ties)} candidate(s) within {TIE_TOL} of it: "
      f"{', '.join(ties.candidate)}")
if chosen["candidate"] == "untuned":
    print("The untuned settings are within the tie range: keeping them (tuning gave no real gain).")
elif len(ties) > 1:
    print("Chose the simplest of the tied candidates (shallowest, then fewest trees).")
print(f"Candidate : {chosen['candidate']}")
print(f"Settings  : {best_params}")
print(f"Trees     : {n_trees}")
print(f"Tuned     : val log loss {chosen['val_logloss']:.5f} (±{chosen['logloss_std']:.5f})  "
      f"acc {chosen['val_acc']:.4f}  AUC {chosen['val_auc']:.4f}")
print(f"Untuned   : val log loss {ref['val_logloss']:.5f} (±{ref['logloss_std']:.5f})  "
      f"acc {ref['val_acc']:.4f}  AUC {ref['val_auc']:.4f}")
print(f"Change    : {chosen['val_logloss'] - ref['val_logloss']:+.5f} log loss")
print("These are VALIDATION scores used for tuning (slightly optimistic). Final numbers come from the test set.")
print(f"\nSaved: best_params_stage{STAGE}.json, tuning_trials_stage{STAGE}.csv, tuning_rerun_stage{STAGE}.csv")

# Optional report figures (need plotly). Saved as interactive HTML files.
try:
    import plotly  # noqa: F401
except ImportError:
    print("(Install plotly to also save the optimization-history and parameter-importance plots.)")
else:
    optuna.visualization.plot_optimization_history(study).write_html(f"tuning_history_stage{STAGE}.html")
    optuna.visualization.plot_param_importances(study).write_html(f"tuning_importance_stage{STAGE}.html")
    print(f"Saved: tuning_history_stage{STAGE}.html, tuning_importance_stage{STAGE}.html")
