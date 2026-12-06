import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, accuracy_score
from features import load, get_X_y
from EVAL import evaluate

STAGE = 3
SEEDS = [1, 2, 3]

X_train, y_train = get_X_y(load("train"), stage=STAGE)
X_val,   y_val   = get_X_y(load("validation"), stage=STAGE)
print(f"Stage {STAGE}: {X_train.shape[1]} features, {len(X_train)} train rows, {len(X_val)} val rows")


def make_nn(layers, alpha, seed):
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=layers, alpha=alpha,
                      learning_rate_init=0.001, max_iter=500,
                      early_stopping=True, n_iter_no_change=10,
                      random_state=seed),
    )


# ---- 1. Tuning: every combination, averaged over seeds, scored on validation ----
results = []
for layers in [(32,), (64, 32), (128, 64)]:
    for alpha in [1e-4, 1e-3, 1e-2]:
        losses, accs, iters = [], [], []
        for seed in SEEDS:
            nn = make_nn(layers, alpha, seed).fit(X_train, y_train)
            p = nn.predict_proba(X_val)[:, 1]
            losses.append(log_loss(y_val, p))
            accs.append(accuracy_score(y_val, p >= 0.5))
            iters.append(nn[-1].n_iter_)          # epochs before early stopping
        results.append({"layers": layers, "alpha": alpha,
                        "val_logloss": np.mean(losses), "logloss_std": np.std(losses),
                        "val_acc": np.mean(accs), "epochs": np.mean(iters)})
        print(results[-1])

table = pd.DataFrame(results).sort_values("val_logloss")
print(table.round(5).to_string(index=False))

# ---- 2. Full evaluation of the best setting (one seed, for the plot and confusion matrix) ----
best = table.iloc[0]
print(f"\nBest: layers={best.layers}, alpha={best.alpha}")
nn = make_nn(best.layers, best.alpha, SEEDS[0]).fit(X_train, y_train)
evaluate(f"NN {best.layers} alpha={best.alpha} - validation", y_val, nn.predict_proba(X_val)[:, 1])