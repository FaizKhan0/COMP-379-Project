# COMP-379-Project

## Updated Project

## XGBoost model

### How to run
1. `python DATA_CSV_GENERATOR.py`: downloads the raw futures data (2020-2026), builds all features
   and writes `final_train.csv` (2023-24), `final_validation.csv` (2025) and `final_test.csv` (2026).
   2020-2022 are used only to warm up Elo ratings.
2. `python elo_sanity_check.py`: optional checks that the Elo features behave as expected.
3. `python XGBoost.py`: trains the XGBoosting model (set `STAGE` at the top) and prints validation metrics.

Requires: pandas, numpy, xgboost, scikit-learn, matplotlib

### Files
| File | Purpose |
|---|---|
| `DATA_CSV_GENERATOR.py` | Cleaning, features (rank, Elo, surface, round...), random A/B swap, time-based split |
| `features.py` | Feature lists for each stage, shared by all models |
| `XGBoost.py` | Trains XGBoost with early stopping on the validation set |
| `EVAL.py` | `evaluate()`: accuracy, log loss, Brier, ROC-AUC, confusion matrix, calibration |
| `elo_sanity_check.py` | Sanity checks for the Elo features |

### Results (validation, 2025)
| Stage | Features | Accuracy | Log loss | ROC-AUC |
|---|---|---|---|---|
| 1 | Rank, points, age, left, unranked, surface | 0.6906 | 0.5878 | 0.7549 |
| 2 | + level, round, home, differences | 0.6908 | 0.5856 | 0.7570 |
| 3 | + Elo, surface Elo, matches played | 0.7130 | 0.5584 | 0.7857 |
| 3 + warm-up | Elo built from 2020 onward | 0.7170 | 0.5532 | 0.7902 |

### Data notes
- `hand_unknown` and height are excluded: they come from a June 2026 player snapshot,
  and whether they are recorded is linked to later career success (leakage).
- Data: Jeff Sackmann's tennis_atp (CC BY-NC-SA 4.0), via the team repo and
  github.com/Aneeshers/tennis-sackmann-archive (2020-2022 warm-up years).

### Final results (test set 2026, 6,879 matches, evaluated once)
Models retrained on 2023-2025 with settings chosen on validation.

| Model | Accuracy | Log loss | Brier | ROC-AUC |
|---|---|---|---|---|
| Constant 0.5 | 0.4989 | 0.6931 | 0.2500 | 0.5000 |
| Higher rank wins | 0.6898 | - | - | - |
| Higher Elo wins | 0.6896 | - | - | - |
| LR rank only | 0.6893 | 0.5875 | 0.2009 | 0.7563 |
| LR stage 3 | 0.7034 | 0.5686 | 0.1931 | 0.7753 |
| NN (32,) | 0.7076 | 0.5680 | 0.1926 | 0.7767 |
| XGBoost untuned | 0.7145 | 0.5591 | 0.1890 | 0.7852 |
| XGBoost tuned | 0.7137 | 0.5591 | 0.1890 | 0.7852 |

NN and XGBoost: mean of 3 seeds. Run with `final_test.py`; full output in `final_test_output.txt`.