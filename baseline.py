import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from features import load, get_X_y
from EVAL import evaluate

train, val = load("train"), load("validation")
y_val = val["a_won"]

# 1. Constant 50%
evaluate("Constant 0.5 - validation", y_val, np.full(len(val), 0.5))

# 2-3. Rule baselines: accuracy only (ties -> coin flip at 0.5, counted as predicting A)
for name, col, better_is in [("Higher rank wins", "rank_log_diff", "lower"),
                              ("Higher Elo wins", "elo_diff",      "higher")]:
    d = val[col] if better_is == "higher" else -val[col]
    p = np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))
    print(f"{name}: accuracy {accuracy_score(y_val, p >= 0.5):.4f}  (ties: {(d == 0).sum()})")

# 4. LR rank-only
lr_rank = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
lr_rank.fit(train[["rank_log_diff"]], train["a_won"])
evaluate("LR rank only - validation", y_val, lr_rank.predict_proba(val[["rank_log_diff"]])[:, 1])

# 5. LR on all stage 3 features (minus one surface column), C tuned on validation
X_train, y_train = get_X_y(train, stage=3)
X_val, _ = get_X_y(val, stage=3)
X_train, X_val = X_train.drop(columns=["surface_Hard"]), X_val.drop(columns=["surface_Hard"])
for C in [0.01, 0.1, 1, 10]:
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    lr.fit(X_train, y_train)
    evaluate(f"LR stage 3 C={C} - validation", y_val, lr.predict_proba(X_val)[:, 1])