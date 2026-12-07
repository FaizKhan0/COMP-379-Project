import pandas as pd
from xgboost import XGBClassifier
from features import load, get_X_y
from EVAL import evaluate

STAGE = 3

X_train, y_train = get_X_y(load("train"), stage=STAGE)
X_val,   y_val   = get_X_y(load("validation"), stage=STAGE)
print(f"Stage {STAGE}: {X_train.shape[1]} features, {len(X_train)} train rows, {len(X_val)} val rows")

model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    n_estimators=5000, early_stopping_rounds=50,   # early stopping picks the real number of trees (~616)
    max_depth=4,
    min_child_weight=3.158796772781772,
    subsample=0.5677161227646316,
    colsample_bytree=0.9310297515024383,
    reg_lambda=0.36501880280311105,
    learning_rate=0.012117026213517661,
    tree_method="hist", device="cuda",             # GPU, the same as tuning
    random_state=42,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)
print("Best number of trees:", model.best_iteration + 1)

# Evaluate on validation set
p = model.predict_proba(X_val)[:, 1]
evaluate(f"XGBoost stage {STAGE} - validation", y_val, p)

imp = pd.Series(model.get_booster().get_score(importance_type="total_gain")).sort_values(ascending=False) # total gain = total gain of splits which use the feature. The higher, the more important the feature.
imp = (imp / imp.sum() * 100).round(1) # prints the percentage of total gain for each feature, rounded to 1 decimal place

print(imp) 
