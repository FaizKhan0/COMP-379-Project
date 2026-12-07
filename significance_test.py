"""
PAIRED BOOTSTRAP SIGNIFICANCE TEST on the test set (2026).

This does NOT change any model, setting or feature: it only measures how certain the
final test results are. The models are refit exactly as in final_test.py (same data,
settings and seeds) to get their test predictions, which are saved to
test_predictions.csv so later runs skip the refitting.

Method:
  - Resample the 6,879 test matches with replacement B times. The same resampled
    matches are used for every model, so each comparison is PAIRED.
  - Each time, compute every model's accuracy, log loss, Brier and AUC
    (for NN and XGBoost: the mean over the 3 seeds, as in final_test.py).
  - 95% confidence interval = the 2.5th and 97.5th percentiles of the B values.
  - Difference between two models: if its 95% CI does not include 0, the difference
    is significant at the 5% level. The bootstrap p-value is two-sided:
    p = 2 * min(share of resamples with diff <= 0, share with diff >= 0).
  - Holm correction is applied across all comparisons (many tests at once).

Usage:
  python significance_test.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import get_X_y, load

warnings.filterwarnings("ignore", message=r".*Falling back to prediction using DMatrix.*")

STAGE      = 3
SEEDS      = [1, 2, 3]            # the same seeds as final_test.py
B          = 2000                 # bootstrap resamples
BOOT_SEED  = 0
PRED_FILE  = "test_predictions.csv"
EPS        = 1e-15                # probability clipping for log loss

# ---------------- Data (same as final_test.py) ----------------
train, val, test = load("train"), load("validation"), load("test")
full = pd.concat([train, val], ignore_index=True)
assert len(train) == 35905 and len(val) == 17870 and len(test) == 6879, "Unexpected row counts"
X_full, y_full = get_X_y(full, stage=STAGE)
X_test, y_test = get_X_y(test, stage=STAGE)
y = y_test.to_numpy()
n = len(y)

# Model names exactly as in final_test_results.csv
with open(f"best_params_stage{STAGE}.json") as f:
    tuned = json.load(f)
rerun = pd.read_csv(f"tuning_rerun_stage{STAGE}.csv")
untuned_trees = int(round(rerun.loc[rerun.candidate == "untuned", "trees"].iloc[0]))
UNTUNED = dict(max_depth=4, min_child_weight=5.0, subsample=0.8,
               colsample_bytree=0.8, reg_lambda=1.0, learning_rate=0.05)

CONST, RANK, ELO = "Constant 0.5", "Higher rank wins", "Higher Elo wins"
LR_RANK, LR3, NN = "LR rank only", "LR stage 3 (C=1)", "NN (32,), alpha=0.001"
XGB_U = f"XGBoost untuned ({untuned_trees} trees)"
XGB_T = f"XGBoost tuned ({tuned['n_trees']} trees)"
RULES = {RANK, ELO}               # 0/1 predictions: accuracy only


def fit_predictions():
    """Refit every model as in final_test.py; return {model: [probs per seed]}."""
    from xgboost import XGBClassifier

    preds = {CONST: [np.full(n, 0.5)]}
    for name, col, sign in [(RANK, "rank_log_diff", -1), (ELO, "elo_diff", 1)]:
        d = sign * test[col].to_numpy()
        preds[name] = [np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))]

    lr_rank = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr_rank.fit(full[["rank_log_diff"]], y_full)
    preds[LR_RANK] = [lr_rank.predict_proba(test[["rank_log_diff"]])[:, 1]]

    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    lr.fit(X_full.drop(columns=["surface_Hard"]), y_full)
    preds[LR3] = [lr.predict_proba(X_test.drop(columns=["surface_Hard"]))[:, 1]]

    preds[NN] = []
    for seed in SEEDS:
        nn = make_pipeline(StandardScaler(),
                           MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, learning_rate_init=0.001,
                                         max_iter=500, early_stopping=True, n_iter_no_change=10,
                                         random_state=seed))
        nn.fit(X_full, y_full)
        preds[NN].append(nn.predict_proba(X_test)[:, 1])
        print(f"  NN seed {seed} done", flush=True)

    for name, params, n_trees in [(XGB_U, UNTUNED, untuned_trees), (XGB_T, tuned["params"], tuned["n_trees"])]:
        preds[name] = []
        for seed in SEEDS:
            m = XGBClassifier(objective="binary:logistic", n_estimators=n_trees,
                              tree_method="hist", device="cuda", random_state=seed, **params)
            m.fit(X_full, y_full)
            preds[name].append(m.predict_proba(X_test)[:, 1])
        print(f"  {name} done", flush=True)
    return preds


# ---------------- 1. Get the test predictions (refit once, then cached) ----------------
if os.path.exists(PRED_FILE):
    print(f"Loading saved predictions from {PRED_FILE}")
    saved = pd.read_csv(PRED_FILE)
    preds = {}
    for col in saved.columns:
        name = col.rsplit("__seed", 1)[0]
        preds.setdefault(name, []).append(saved[col].to_numpy())
else:
    print("Refitting the models as in final_test.py to get their test predictions...")
    preds = fit_predictions()
    pd.DataFrame({f"{name}__seed{i + 1}": p for name, ps in preds.items() for i, p in enumerate(ps)}
                 ).to_csv(PRED_FILE, index=False)
    print(f"Saved: {PRED_FILE}")
models = list(preds)

# ---------------- 2. Per-match scores (averaged over seeds) ----------------
# Accuracy, log loss and Brier are averages over matches, so the mean over seeds of each
# metric equals the metric of the per-match mean over seeds. AUC is not, so it is
# computed per seed and averaged, as in final_test.py.
per_match = {}
for name, ps in preds.items():
    P = np.vstack(ps)
    Pc = np.clip(P, EPS, 1 - EPS)
    per_match[name] = {
        "accuracy": ((P >= 0.5) == (y == 1)).mean(axis=0),
        "log_loss": (-(y * np.log(Pc) + (1 - y) * np.log(1 - Pc))).mean(axis=0),
        "brier":    ((P - y) ** 2).mean(axis=0),
    }


def metrics_of(name):
    return ["accuracy"] if name in RULES else ["accuracy", "log_loss", "brier", "auc"]


def point(name, metric, rows=slice(None)):
    if metric == "auc":
        return np.mean([roc_auc_score(y[rows], p[rows]) for p in preds[name]])
    return per_match[name][metric][rows].mean()


# ---------------- 3. Check: the predictions reproduce final_test_results.csv ----------------
if os.path.exists("final_test_results.csv"):
    ref = pd.read_csv("final_test_results.csv").set_index("model")
    worst = 0.0
    for name in models:
        for metric in metrics_of(name):
            if name in ref.index and not pd.isna(ref.loc[name, metric]):
                worst = max(worst, abs(point(name, metric) - ref.loc[name, metric]))
    print(f"Largest difference from final_test_results.csv: {worst:.6f}")
    if worst > 0.001:
        print("WARNING: these predictions do not match the final test run closely. "
              "Delete test_predictions.csv and check that the settings match final_test.py.")

# ---------------- 4. Bootstrap ----------------
print(f"\nBootstrapping {B} resamples of the {n} test matches...", flush=True)
rng = np.random.default_rng(BOOT_SEED)
idx = rng.integers(0, n, size=(B, n), dtype=np.int32)

boot = {name: {} for name in models}
for name in models:
    for metric in metrics_of(name):
        if metric == "auc":
            continue
        boot[name][metric] = per_match[name][metric][idx].mean(axis=1)

for b in range(B):                       # AUC needs a full computation per resample
    rows = idx[b]
    for name in models:
        if "auc" in metrics_of(name):
            boot[name].setdefault("auc", np.empty(B))[b] = point(name, "auc", rows)
    if (b + 1) % 500 == 0:
        print(f"  {b + 1}/{B}", flush=True)

# ---------------- 5. 95% CI of each model's metrics ----------------
model_rows = []
for name in models:
    row = {"model": name}
    for metric in metrics_of(name):
        lo, hi = np.percentile(boot[name][metric], [2.5, 97.5])
        row[metric] = point(name, metric)
        row[metric + "_ci_low"], row[metric + "_ci_high"] = lo, hi
    model_rows.append(row)
model_table = pd.DataFrame(model_rows)

print("\n================ EACH MODEL: test score [95% CI] ================")
for _, r in model_table.iterrows():
    parts = [f"{m} {r[m]:.4f} [{r[m + '_ci_low']:.4f}, {r[m + '_ci_high']:.4f}]"
             for m in ["accuracy", "log_loss", "brier", "auc"] if not pd.isna(r.get(m))]
    print(f"{r.model:28} " + " | ".join(parts))

# ---------------- 6. Paired comparisons ----------------
PAIRS = [(XGB_T, XGB_U), (XGB_T, NN), (XGB_T, LR3), (XGB_T, LR_RANK), (XGB_T, RANK), (XGB_T, ELO),
         (XGB_U, NN), (NN, LR3), (LR3, LR_RANK)]
LOWER_IS_BETTER = {"log_loss", "brier"}

rows = []
for a, b_ in PAIRS:
    for metric in metrics_of(a):
        if metric not in metrics_of(b_):
            continue
        d = boot[a][metric] - boot[b_][metric]
        diff = point(a, metric) - point(b_, metric)
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, max(1.0 / B, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        a_better = diff < 0 if metric in LOWER_IS_BETTER else diff > 0
        rows.append({"model_a": a, "model_b": b_, "metric": metric, "diff_a_minus_b": diff,
                     "ci_low": lo, "ci_high": hi, "p_value": p,
                     "better": a if a_better else b_})
comp = pd.DataFrame(rows)

# Holm correction across all comparisons
order = np.argsort(comp.p_value.to_numpy())
m = len(comp)
holm = np.empty(m)
running = 0.0
for rank, i in enumerate(order):
    running = max(running, (m - rank) * comp.p_value.iloc[i])
    holm[i] = min(1.0, running)
comp["p_holm"] = holm
comp["significant_holm_5pct"] = comp.p_holm < 0.05

print("\n================ PAIRED DIFFERENCES (A - B) on test, 95% bootstrap CI ================")
print("log loss / Brier: negative = A better. accuracy / AUC: positive = A better.")
print(f"p-values are bootstrap estimates; the smallest possible value is 1/B = {1 / B:.4f}.\n")
for _, r in comp.iterrows():
    sig = "SIGNIFICANT" if r.significant_holm_5pct else "not significant"
    print(f"{r.model_a:28} vs {r.model_b:28} {r.metric:8} diff {r.diff_a_minus_b:+.4f} "
          f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]  p {r.p_value:.4f}  Holm p {r.p_holm:.4f}  {sig}")

model_table.to_csv("significance_model_cis.csv", index=False)
comp.to_csv("significance_results.csv", index=False)
print("\nSaved: significance_model_cis.csv, significance_results.csv")
