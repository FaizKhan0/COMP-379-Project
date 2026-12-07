"""
FINAL TEST RUN: run once, after all decisions are frozen.
Every model is retrained on train + validation (2023-2025) with its chosen
settings and evaluated once on the untouched test set (2026).

Fixing a real bug (crash, wrong file/column) is fine. Changing settings,
features or models because of these results is not: that would turn the
test set into a second validation set.
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")                      # save calibration plots, don't open windows
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from EVAL import evaluate
from features import get_X_y, load

# Known, harmless: model on GPU, pandas data on CPU (prediction copies the data).
warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix.*")

STAGE = 3
SEEDS = [1, 2, 3]

# ---------------- Data: fit on 2023-2025, test on 2026 ----------------
train, val, test = load("train"), load("validation"), load("test")
full = pd.concat([train, val], ignore_index=True)
assert len(train) == 35905 and len(val) == 17870 and len(test) == 6879, "Unexpected row counts"

X_full, y_full = get_X_y(full, stage=STAGE)
X_test, y_test = get_X_y(test, stage=STAGE)
print(f"Fit on {len(X_full)} matches (2023-2025), test on {len(X_test)} matches (2026), "
      f"{X_full.shape[1]} features\n")

results = []


def record(name, probs, prob_metrics=True):
    """probs: list of probability arrays (one per seed). Stores mean ± std of each metric."""
    row = {"model": name, "seeds": len(probs)}
    scores = {"accuracy": [accuracy_score(y_test, p >= 0.5) for p in probs]}
    if prob_metrics:
        scores["log_loss"] = [log_loss(y_test, p) for p in probs]
        scores["brier"] = [brier_score_loss(y_test, p) for p in probs]
        scores["auc"] = [roc_auc_score(y_test, p) for p in probs]
    for k, v in scores.items():
        row[k] = np.mean(v)
        row[k + "_std"] = np.std(v)
    results.append(row)


# ---------------- 1. Constant 50% ----------------
p = np.full(len(test), 0.5)
evaluate("FINAL Constant 0.5 - test", y_test, p)
record("Constant 0.5", [p])

# ---------------- 2-3. Rule baselines (accuracy only) ----------------
for name, col, sign in [("Higher rank wins", "rank_log_diff", -1), ("Higher Elo wins", "elo_diff", 1)]:
    d = sign * test[col]
    p = np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))
    record(name, [p], prob_metrics=False)
    print(f"{name}: test accuracy {accuracy_score(y_test, p >= 0.5):.4f} (ties: {(d == 0).sum()})")

# ---------------- 4. LR rank only ----------------
lr_rank = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
lr_rank.fit(full[["rank_log_diff"]], y_full)
p = lr_rank.predict_proba(test[["rank_log_diff"]])[:, 1]
evaluate("FINAL LR rank only - test", y_test, p)
record("LR rank only", [p])

# ---------------- 5. LR stage 3, C = 1 ----------------
lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
lr.fit(X_full.drop(columns=["surface_Hard"]), y_full)
p = lr.predict_proba(X_test.drop(columns=["surface_Hard"]))[:, 1]
evaluate("FINAL LR stage 3 - test", y_test, p)
record("LR stage 3 (C=1)", [p])

# ---------------- 6. NN (32,), alpha = 0.001 ----------------
probs = []
for seed in SEEDS:
    nn = make_pipeline(StandardScaler(),
                       MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, learning_rate_init=0.001,
                                     max_iter=500, early_stopping=True, n_iter_no_change=10,
                                     random_state=seed))
    nn.fit(X_full, y_full)
    probs.append(nn.predict_proba(X_test)[:, 1])
evaluate("FINAL NN (32,) - test", y_test, probs[0])
record("NN (32,), alpha=0.001", probs)

# ---------------- 7-8. XGBoost: untuned and tuned, fixed tree counts ----------------
with open(f"best_params_stage{STAGE}.json") as f:
    tuned = json.load(f)
rerun = pd.read_csv(f"tuning_rerun_stage{STAGE}.csv")
untuned_trees = int(round(rerun.loc[rerun.candidate == "untuned", "trees"].iloc[0]))
UNTUNED = dict(max_depth=4, min_child_weight=5.0, subsample=0.8,
               colsample_bytree=0.8, reg_lambda=1.0, learning_rate=0.05)

best_probs = None
for name, params, n_trees in [("XGBoost untuned", UNTUNED, untuned_trees),
                              ("XGBoost tuned", tuned["params"], tuned["n_trees"])]:
    probs = []
    for seed in SEEDS:
        m = XGBClassifier(objective="binary:logistic", n_estimators=n_trees,
                          tree_method="hist", device="cuda", random_state=seed, **params)
        m.fit(X_full, y_full)
        probs.append(m.predict_proba(X_test)[:, 1])
    evaluate(f"FINAL {name} - test", y_test, probs[0])
    record(f"{name} ({n_trees} trees)", probs)
    best_probs = probs[0]          # ends as tuned XGBoost (seed 1), used for the breakdown

# ---------------- Results table ----------------
table = pd.DataFrame(results)
cols = ["model", "accuracy", "log_loss", "brier", "auc", "accuracy_std", "log_loss_std", "seeds"]
print("\n================ FINAL TEST RESULTS (2026, used once) ================")
print(table[cols].round(4).to_string(index=False))
table.to_csv("final_test_results.csv", index=False)

# ---------------- Where the best model works and where it fails ----------------
bd = test[["surface", "is_M25", "rank_log_diff", "a_matches", "b_matches"]].copy()
bd["y"], bd["p"] = y_test.values, best_probs
bd["correct"] = (bd.p >= 0.5) == (bd.y == 1)
bd["rank_gap"] = pd.cut(bd.rank_log_diff.abs(), [-0.01, 0.25, 0.75, 1.5, 10],
                        labels=["close", "moderate", "large", "huge"])
bd["experience"] = np.where(np.minimum(bd.a_matches, bd.b_matches) < 10,
                            "a newcomer (<10 matches)", "both experienced")
bd["confidence"] = pd.cut((bd.p - 0.5).abs() + 0.5, [0.5, 0.6, 0.7, 0.8, 1.0],
                          labels=["50-60%", "60-70%", "70-80%", "80-100%"], include_lowest=True)


def by(group):
    g = bd.groupby(group, observed=True)
    return pd.DataFrame({"matches": g.size(), "accuracy": g.correct.mean(),
                         "log_loss": g.apply(lambda x: log_loss(x.y, x.p, labels=[0, 1]))}).round(4)


print("\n================ BREAKDOWN: XGBoost tuned on test ================")
for group in ["surface", "is_M25", "rank_gap", "experience", "confidence"]:
    print(f"\nBy {group}:")
    print(by(group).to_string())

print("\nSaved: final_test_results.csv and calibration_FINAL_*.png")
