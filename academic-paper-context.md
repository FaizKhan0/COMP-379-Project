# Academic Paper Context: Predicting ATP Futures (ITF M15/M25) Match Outcomes with Gradient-Boosted Trees and Leakage-Free Elo Features

- *Date:* 2026-12-06
- *Context:* Final Semester ML Team Project (Academic Paper), COMP-379. Team repository: https://github.com/FaizKhan0/COMP-379-Project (work on branch `sean_changes`, Pull Request #1, **not yet merged into `main`**)
- *Abstract / Core Contribution:* We study whether the winner of a men's professional tennis match at the lowest tier of the pro tour (ITF World Tennis Tour M15/M25 "futures" events) can be predicted from information available before the match. We frame it as binary classification on a player-symmetric representation (randomly assigned players A/B, label = "A won"). We engineer leakage-checked features, including pre-match overall and surface-specific Elo ratings warmed up on three prior seasons, and train an XGBoost classifier with a strict chronological split (train 2023–2024, validation 2025, test Jan–Jun 2026). On the held-out 2026 test set (6,879 matches), the tuned XGBoost model reaches 71.37% accuracy, log loss 0.5591, Brier score 0.1890 and ROC-AUC 0.7852 (mean of 3 seeds). That is +2.4 accuracy points over the "higher-ranked player wins" rule (68.98%; paired bootstrap 95% CI of the difference [+1.5, +3.3] points). XGBoost is also significantly better than logistic regression and a small neural network on log loss, Brier score and ROC-AUC (Holm-adjusted p ≤ 0.015). The main takeaways: Elo features account for most of the gain over ranking-based features, and hyperparameter tuning brought no gain (tuned vs untuned test log loss difference 0.0000, 95% CI [−0.0005, +0.0005]).

---

## 1. Problem Formulation & Related Context

- *Research Question / Hypothesis:*
  - **Task:** Supervised binary classification with probabilistic output. For each completed match, predict P(player A wins) using only pre-match information.
  - **Formal statement:** Given a match *m* between players A and B with feature vector **x**_m (each player's ranking, ranking points, age, handedness, home status, pre-match Elo ratings and experience, plus match context such as surface, tournament tier and round), learn f(**x**_m) ≈ P(y_m = 1), where y_m = 1 if A won. A and B are assigned at random, so the base rate is ≈ 50%.
  - **Hypotheses tested:** (H1) A gradient-boosted tree model beats simple ranking-based rules and linear/neural baselines on the same rows. (H2) Dynamic skill ratings (Elo) add information beyond official ATP rankings at the futures level. (H3) Hyperparameter tuning improves over sensible default settings. Outcome: H1 supported, statistically significant on the probabilistic metrics against all baselines (modest margin; the accuracy gain over the MLP is not significant after Holm correction). H2 supported (the Elo stage gave the largest validation gain, and LR with the stage-3 features significantly beat rank-only LR on test). H3 not supported (no significant test difference between tuned and untuned XGBoost).
- *Theoretical / Methodological Motivation:*
  - The features are tabular, heterogeneous (log-scaled ranks, binary flags, one-hot categories, ratings) and moderately sized (~54k training matches). Gradient-boosted decision trees are a strong standard for such data. They are invariant to monotone feature scaling and capture non-linear interactions (for example, rank gap × experience). [CITATION NEEDED: XGBoost original paper, Chen & Guestrin 2016]
  - ATP rankings are a lagging, points-based measure (rolling 52-week totals). At the futures level many players are unranked or have few matches, so rankings are noisy. Elo ratings update after every match and give a skill estimate that depends on the opponent. [CITATION NEEDED: Elo rating system; FiveThirtyEight tennis Elo methodology (K-factor 250/(n+5)^0.4)]
  - Probabilistic metrics (log loss, Brier) are emphasized alongside accuracy because well-calibrated win probabilities are the more useful output (for example, for comparison to betting markets) and are more sensitive to model quality than accuracy. [CITATION NEEDED: proper scoring rules / Brier score]
  - The futures tier is less studied than Grand Slam/ATP-tour prediction [CITATION NEEDED: prior tennis prediction literature, e.g., Kovalchik 2016 "Searching for the GOAT of tennis win prediction"]. **No literature review was done in this project.** Related-work claims must be sourced by the paper writer.

---

## 2. Dataset & Experimental Setup

- *Dataset Description:*
  - **Source:** Jeff Sackmann's `tennis_atp` match data (license CC BY-NC-SA 4.0) [CITATION NEEDED: Sackmann, tennis_atp GitHub repository]. Files used: `atp_matches_futures_2023.csv`, `…_2024.csv`, `…_2025.csv` and `Tennis matches_2026.csv` from the team repo. The warm-up years 2020–2022 (`atp_matches_futures_2020–2022.csv`) come from the archival mirror https://github.com/Aneeshers/tennis-sackmann-archive (`atp/` folder). [MISSING / VERIFY IN CODE: exact provenance of `Tennis matches_2026.csv`; it was added to the team repo by a teammate and is assumed to be the Sackmann 2026 futures file]
  - **Scope:** Men's ITF futures, two tiers only: M15 and M25 (`tourney_level` ∈ {15, 25}), all best-of-3, draw size 32, rounds R32, R16, QF, SF, F.
  - **Final sample sizes (after cleaning)** (source: `DATA_CSV_GENERATOR.py` output, re-verified from the generated CSVs):

    | Split | Seasons | Matches | Date range (tourney_date) | Share | A-won rate | M25 share |
    |---|---|---|---|---|---|---|
    | Train | 2023–2024 | 35,905 | 2023-01-02 to 2024-12-16 | 59.2% | 50.2% | 42.0% |
    | Validation | 2025 | 17,870 | 2024-12-30 to 2025-12-29 | 29.5% | 50.5% | 37.0% |
    | Test | 2026 (partial year) | 6,879 | 2026-01-05 to 2026-06-01 | 11.3% | 49.9% | 36.7% |
    | Total | | 60,654 | | | | |

    (Season comes from the first 4 characters of `tourney_id`, so the "2025" season includes a tournament that started 2024-12-30.)
  - **Class balance:** balanced by construction (random A/B swap); A won 49.9–50.5% in every split.
  - **Surface distribution:** train Hard 18,876 / Clay 16,503 / Carpet 340 / Grass 186; validation 9,672 / 7,988 / 148 / 62; test 4,327 / 2,429 / 62 / 61.
  - **Key raw variables:** `winner_/loser_` + `id`, `rank`, `rank_points`, `age`, `hand`, `ht`, `ioc`; `surface`, `tourney_level`, `tourney_id`, `tourney_date`, `round`, `score`.
  - **Raw row counts before cleaning, and the number of walkovers/missing scores removed:** [MISSING / VERIFY IN CODE: not recorded; re-run `DATA_CSV_GENERATOR.py` with counts added if needed]. For reference, the raw 2025 file had 17,906 rows during exploration, and 17,870 remain after cleaning.

- *Preprocessing & Leakage Prevention:*
  - **Time-based split, no shuffling across time:** train 2023–24, validation 2025, test 2026. There is no stratification and no cross-validation. The test set was evaluated **once**, after all model, feature and hyperparameter decisions were frozen (`final_test.py` header documents this protocol).
  - **Label-leakage fix (player symmetry):** raw rows are organized as winner/loser. Each 2023+ match is randomly assigned so that the winner is "A" or "B" (NumPy `default_rng(42)`, swap if U < 0.5). Label `a_won` = 1 if A is the winner. Random numbers are drawn only for 2023+ rows, so adding warm-up years did not change the A/B assignments. The team's earlier split files (`tennis_train/validation/test.csv`, produced by `Spilt2023-2026.py`) contained a label leak (winner/loser structure). They are **superseded** by `DATA_CSV_GENERATOR.py`.
  - **Row filtering:** matches with a missing score and walkovers (`score` contains "W/O") are dropped. Retirements are **kept** (the match was played and has a winner).
  - **Surface cleaning:** whitespace stripped and case normalized (`"clay"` → `"Clay"`). Raw data had 6 distinct surface strings, which became 4 categories.
  - **Missing values (all fill statistics come from training rows only):**
    - Unranked players: rank filled with (worst rank in train) + 1, plus a binary `*_unranked` flag. [MISSING / VERIFY IN CODE: the numeric value of `worst`, which is not printed]
    - Missing ranking points → 0 (then log1p).
    - Missing age → median age in train.
  - **Transformations:** `rank_log = log(rank)`, `points_log = log1p(points)`. There is no scaling for the tree models (not needed). The LR and NN baselines use `StandardScaler` inside an sklearn `Pipeline`, fit on training data only.
  - **Encoding:** surface one-hot over the fixed list {Hard, Clay, Grass, Carpet} (identical columns in all splits; LR drops `surface_Hard` to avoid collinearity). Tournament tier becomes binary `is_M25`. Round becomes ordinal `round_num` (R32=0, R16=1, QF=2, SF=3, F=4).
  - **Leakage audit of player attributes (rejected features):**
    - `hand` and `height` (`ht`) in the match files match the June-2026 `atp_players.csv` snapshot in 99.9–100% of rows for every year 2020–2026. They are therefore **retroactive player-file values, not match-day records**.
    - Missingness grows toward recent years and is asymmetric by outcome. Hand unknown: winners 9.0% vs losers 22.2% (2023), 35.6% vs 51.7% (2026). Height missing: winners 14.5% vs losers 30.5% (2023), 45.5% vs 61.5% (2026). So "data was recorded" is a proxy for later career success, which is future information.
    - In matches where exactly one player's hand was unknown (22,219 matches), the known-hand player won 71.3%.
    - **Decision:** `*_hand_unknown` and height were removed. The left-handed flag (`*_left`) was kept (handedness itself is fixed over a career).
    - Ranking and age are documented by Sackmann as of `tourney_date` (pre-tournament), so they are pre-match information. [CITATION NEEDED: Sackmann tennis_atp README, column definitions]
  - **Elo leakage control:** ratings are recorded **before** each match's update. Matches are processed in chronological order (sorted by `tourney_date`, then `tourney_id`, then `round_num`).
  - **Warm-up rows (2020–2022)** feed only the Elo/experience state. They are never written to any split.

- *Feature Engineering:* final feature set "stage 3", 30 features (source: `features.py`):
  - **Stage 1 (14):** `a/b_rank_log`, `a/b_points_log`, `a/b_age`, `a/b_left`, `a/b_unranked`, `surface_Hard/Clay/Grass/Carpet`.
  - **Stage 2 (+8 = 22):** `is_M25`, `round_num`, `a/b_home` (player's IOC country = tournament country, parsed from the 4th field of `tourney_id`, e.g. `2025-M-ITF-AUS-2025-007` → AUS), and A−B differences `rank_log_diff`, `points_log_diff`, `age_diff`, `home_diff`.
  - **Stage 3 (+8 = 30):** `a/b_elo`, `elo_diff`, `a/b_surf_elo`, `surf_elo_diff`, `a/b_matches` (matches played before this match, including warm-up years).
  - **Elo specification:** initial rating 1500; expected score E = 1/(1+10^((R_B−R_A)/400)); K-factor per player K(n) = 250/(n+5)^0.4, where n = that player's prior match count (overall Elo) or prior matches on that surface (surface Elo). Surface Elo is a separate rating per (player, surface). There is no decay for inactivity and no margin-of-victory adjustment.
  - **Elo sanity checks** (source: `elo_sanity_check.py` output, after warm-up): higher-Elo player won 69.6% of validation matches (higher surface-Elo: 68.9%); corr(`elo_diff`, `rank_log_diff`) = −0.81; the std of A's Elo grows from 160.6 (Jan 2023) to 172.7 (Dec 2024); `matches` ranges from 0 to 341.
  - **Ablations run:** stage 1 → 2 → 3 → 3 + Elo warm-up (Section 4), plus a stage-1 run with the leaky `hand_unknown` features before they were removed.

- *Environment & Reproducibility:*
  - **Software:** Python 3.13.14; xgboost 3.4.1 (CUDA build); scikit-learn 1.9.1; pandas 3.0.6; numpy 2.2.6; optuna 5.1.0; matplotlib 3.11.2; plotly (for Optuna HTML plots) [MISSING / VERIFY IN CODE: plotly version].
  - **Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU; Windows 11.
  - **Seeds:** A/B swap `default_rng(42)`. Optuna TPE sampler seed 42. Tuning trials averaged over XGBoost seeds {1, 2, 3}, and the top-10 rerun used seeds {11, 12, 13, 14, 15}. Final test: NN and XGBoost over seeds {1, 2, 3}. `XGBoost.py` development runs: `random_state=42`. Significance test: 2,000 bootstrap resamples, resampling seed 0 (`default_rng(0)`).
  - **Runtime:** one XGBoost fit (untuned settings, early stopping, ~120–212 trees) took ~3.9–4.1 s on CPU vs ~0.55–0.58 s on GPU (first GPU fit 1.8 s including initialization; first CPU fit 7.5 s), about a 7× speed-up (source: GPU timing check pasted in the session; the script was a temporary scratch file and is not in the repo). The full 100-trial Optuna run plus rerun completed on the GPU. [MISSING / VERIFY IN CODE: total tuning wall-clock time was not recorded]
  - **Reproduce:** `python DATA_CSV_GENERATOR.py` (downloads raw data and writes `final_{train,validation,test}.csv`) → `python XGBoost.py` / `baseline.py` / `neuralnet.py` (validation) → `python tune_xgboost_optuna.py 100` → `python final_test.py` (test, run once) → `python significance_test.py` (paired bootstrap on the test predictions; refits the final models with identical settings and seeds, caches them in `test_predictions.csv`, and verified that they reproduce `final_test_results.csv` exactly, max difference 0.000000).

---

## 3. Methodology & Model Architecture

- *Baselines:* all evaluated on exactly the same rows (all validation or all test matches):
  1. **Constant 0.5:** always predicts 50%.
  2. **Higher-ranked player wins:** rule on `rank_log_diff`; ties (equal rank, e.g. both unranked) get 0.5 and are counted as predicting A. Accuracy only.
  3. **Higher-Elo player wins:** rule on `elo_diff`, same tie handling. Accuracy only.
  4. **Logistic regression, rank only:** `StandardScaler` + `LogisticRegression` on `rank_log_diff` alone (a calibrated version of baseline 2).
  5. **Logistic regression, stage 3:** all 30 features minus `surface_Hard`, `StandardScaler`, L2 penalty; C ∈ {0.01, 0.1, 1, 10} compared on validation (results nearly identical), C = 1 used for the final test; `max_iter=2000`.
  6. **Neural network (MLP):** sklearn `MLPClassifier` in a pipeline with `StandardScaler`. Grid over hidden layers {(32,), (64, 32), (128, 64)} × L2 alpha {1e-4, 1e-3, 1e-2}, each averaged over seeds {1, 2, 3}. Selected: **one hidden layer of 32 units, alpha = 1e-3**; Adam optimizer (sklearn default), ReLU (default), `learning_rate_init=0.001`, `max_iter=500`, `early_stopping=True` (sklearn's internal 10% validation split from the training data), `n_iter_no_change=10`, log-loss objective.

- *Proposed / Final Model:* **XGBoost `XGBClassifier`** (gradient-boosted decision trees)
  - Objective `binary:logistic` (minimizes log loss / binary cross-entropy); `tree_method="hist"`, `device="cuda"`.
  - **Tuned hyperparameters** (Optuna trial 73; source: `best_params_stage3.json`): `max_depth=4`, `min_child_weight=3.1588`, `subsample=0.5677`, `colsample_bytree=0.9310`, `reg_lambda=0.3650`, `learning_rate=0.01212`. Other parameters at XGBoost defaults (e.g. `gamma=0`, `reg_alpha=0`).
  - **Number of trees:** chosen by early stopping on validation log loss (patience 50, cap 5,000) during tuning. The mean over the 5 rerun seeds was **616** trees. For the final model, which is **retrained on train + validation (53,775 matches)**, this fixed tree count is used (no early stopping, since validation is part of the training data).
  - **Untuned reference ("default") settings:** `max_depth=4`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `learning_rate=0.05`. Early stopping gives ~173 trees (rerun mean 172.8). These were the settings used for all feature-stage ablations.
  - Decision threshold 0.5 for accuracy/confusion matrix.

- *Hyperparameter Tuning:*
  - **Strategy:** Optuna 5.1.0, TPE sampler (`multivariate=True`, seed 42), 100 trials, minimizing mean **validation log loss** over 3 seeds per trial. Trial 0 was enqueued as the untuned settings. The study is stored in SQLite (`xgb_stage3_warmup_v1`).
  - **Protocol:** train on 2023–24, early-stop and score on 2025 validation. The test set is never loaded in the tuning script. **No cross-validation** (a single chronological hold-out was used to respect time order).
  - **Search ranges:** `max_depth` int [2, 6]; `min_child_weight` [1, 30] (log); `subsample` [0.5, 1.0]; `colsample_bytree` [0.4, 1.0]; `reg_lambda` [0.01, 20] (log); `learning_rate` [0.01, 0.1] (log). Tree count was not searched (early stopping).
  - **Selection rule (to counter selection noise):** the top 10 trials plus the untuned settings were **re-scored with 5 new seeds** (11–15). Candidates within **0.0002** log loss of the best rerun score (≈ the seed-to-seed spread) count as ties. If the untuned settings were among the ties they would be kept. Otherwise the simplest tied candidate wins (shallowest depth → fewest trees → largest `min_child_weight`). Result: the best rerun was trial 90 (0.55283). **Trial 73 (0.55294)** was chosen as the tied candidate with the fewest trees. The untuned settings (0.55323) fell just outside the tie range.
  - Earlier, a manual step-wise grid-search script (`XGBOOST_TUNEing.py`) was drafted but **not used** for the reported results.

---

## 4. Quantitative Results & Ablations

### 4.1 Main results: held-out test set (2026, 6,879 matches, evaluated once)

All models retrained on train + validation (2023–2025, 53,775 matches). NN and XGBoost: mean ± std over seeds {1, 2, 3}; other models are deterministic (1 run). Brier/AUC std are given in the CSV.

| Model | Accuracy | Log loss | Brier | ROC-AUC | Seeds | Source |
|---|---|---|---|---|---|---|
| Constant 0.5 | 0.4989 | 0.6931 | 0.2500 | 0.5000 | 1 | `final_test_results.csv` |
| Higher-ranked wins (rule) | 0.6898 | — | — | — | 1 | `final_test_results.csv` (131 rank ties) |
| Higher-Elo wins (rule) | 0.6896 | — | — | — | 1 | `final_test_results.csv` (4 Elo ties) |
| LR, rank only | 0.6893 | 0.5875 | 0.2009 | 0.7563 | 1 | `final_test_results.csv` |
| LR, stage 3 (C=1) | 0.7034 | 0.5686 | 0.1931 | 0.7753 | 1 | `final_test_results.csv` |
| MLP (32,), α=1e-3 | 0.7076 ± 0.0016 | 0.5680 ± 0.0014 | 0.1926 ± 0.0006 | 0.7767 ± 0.0013 | 3 | `final_test_results.csv` |
| XGBoost untuned (173 trees) | **0.7145 ± 0.0008** | 0.5591 ± 0.00004 | 0.1890 ± 0.00004 | 0.7852 ± 0.0001 | 3 | `final_test_results.csv` |
| **XGBoost tuned (616 trees)** | 0.7137 ± 0.0004 | **0.5591 ± 0.00006** | **0.1890 ± 0.00004** | **0.7852 ± 0.0001** | 3 | `final_test_results.csv` |

- Tuned XGBoost vs the rank rule: +2.39 accuracy points (0.7137 vs 0.6898); log loss 0.5591 vs 0.5875 for the calibrated rank-only LR (source: `final_test_results.csv`).
- Tuned and untuned XGBoost are **indistinguishable** on test (log loss 0.55907 vs 0.55912; accuracy difference 0.08 points, not significant: p = 0.35, see 4.5) (source: `final_test_results.csv`; `significance_results.csv`).
- Seed-1 confusion matrix, tuned XGBoost (rows = true B-won/A-won, columns = predicted): [[2444, 1003], [970, 2462]]. Errors are symmetric (source: `final_test_output.txt`).
- Calibration (tuned XGBoost, 10 quantile bins, predicted → observed): 0.11→0.12, 0.21→0.21, 0.30→0.28, 0.38→0.38, 0.46→0.44, 0.54→0.54, 0.62→0.63, 0.70→0.68, 0.79→0.81, 0.89→0.90. Calibration is good across the range (source: `final_test_output.txt`; figure `calibration_FINAL_XGBoost_tuned_-_test.png`).

### 4.2 Validation results (2025, 17,870 matches; used for model selection)

| Model | Accuracy | Log loss | Brier | ROC-AUC | Source |
|---|---|---|---|---|---|
| Constant 0.5 | 0.5046 | 0.6931 | 0.2500 | 0.5000 | `baseline.py` output (session log) |
| Higher-ranked wins | 0.6912 | — | — | — | `baseline.py` output (309 ties) |
| Higher-Elo wins | 0.6951 | — | — | — | `baseline.py` output (27 ties) |
| LR rank only | 0.6910 | 0.5869 | 0.2008 | 0.7563 | `baseline.py` output |
| LR stage 3, C=0.01 / 0.1 / 1 / 10 | 0.7077 / 0.7079 / 0.7079 / 0.7080 | 0.5612 / 0.5611 / 0.5611 / 0.5611 | 0.1903 / 0.1902 / 0.1902 / 0.1902 | 0.7821 / 0.7822 / 0.7822 / 0.7822 | `baseline.py` output |
| MLP (32,), α=1e-3 (seed 1) | 0.7123 | 0.5591 | 0.1893 | 0.7845 | `neuralnet.py` output |
| XGBoost stage 3 + warm-up, untuned (seed 42, 145 trees) | 0.7170 | 0.5532 | 0.1869 | 0.7902 | `XGBoost.py` output; `README.md` |
| XGBoost untuned, rerun mean of 5 seeds | 0.7147 | 0.55323 ± 0.00016 | 0.1869 | 0.7900 | `tuning_rerun_stage3.csv` |
| XGBoost tuned (trial 73), rerun mean of 5 seeds | 0.7156 | 0.55294 ± 0.00010 | 0.1868 | 0.7904 | `best_params_stage3.json` |

Note: XGBoost validation numbers are **slightly optimistic**, because validation was also used for early stopping and tuning. "Session log" means the output was printed to the console and pasted during development, but not saved to a file in the repo. [VERIFY: re-run `baseline.py` / `neuralnet.py` to regenerate a saved log if needed]

### 4.3 Ablation studies / sensitivity analysis

**Feature-stage ablation** (XGBoost, untuned settings, `random_state=42`, early stopping on validation, validation set):

| Configuration | # features | Trees | Accuracy | Log loss | Brier | ROC-AUC | Source |
|---|---|---|---|---|---|---|---|
| Stage 1 + leaky `hand_unknown` (rejected) | 16 | 97 | 0.6893 | 0.5869 | 0.2009 | 0.7556 | session log |
| Stage 1 (clean) | 14 | 98 | 0.6906 | 0.5878 | 0.2012 | 0.7549 | `README.md`; session log |
| Stage 2 (+ tier, round, home, differences) | 22 | 99 | 0.6908 | 0.5856 | 0.2004 | 0.7570 | `README.md`; session log |
| Stage 3 (+ Elo, surface Elo, experience), no warm-up | 30 | 133 | 0.7130 | 0.5584 | 0.1889 | 0.7857 | `README.md`; session log |
| Stage 3 + Elo warm-up (2020–22) | 30 | 145 | **0.7170** | **0.5532** | **0.1869** | **0.7902** | `README.md`; session log |

- Context features (stage 2) gave almost nothing (−0.0022 log loss). **Elo features gave the largest single improvement** (−0.0272 log loss, +2.2 accuracy points). Warm-up gave a further −0.0052 log loss / +0.4 points.
- Removing the leaky `hand_unknown` flags changed log loss by only +0.0010 (0.5869 → 0.5878). The leak was real but small in effect; the flags carried 3.2% of total gain in that run.

**Neural-network architecture sensitivity** (validation log loss, mean ± std over 3 seeds; source: `neuralnet.py` output, session log):

| Layers \ α | 1e-4 | 1e-3 | 1e-2 |
|---|---|---|---|
| (32,) | 0.55898 ± 0.00011 | **0.55898 ± 0.00011** (acc 0.7118) | 0.55906 ± 0.00018 |
| (64, 32) | 0.56171 ± 0.00170 | 0.56061 ± 0.00040 | 0.56137 ± 0.00090 |
| (128, 64) | 0.56017 ± 0.00118 | 0.56137 ± 0.00171 | 0.56030 ± 0.00092 |

Larger networks were slightly worse and less stable. Early stopping triggered after ~14–34 epochs.

**Logistic-regression regularization sensitivity:** C from 0.01 to 10 changed validation log loss by < 0.0002 (see 4.2).

**XGBoost hyperparameter sensitivity** (100 Optuna trials, mean of 3 seeds; source: `tuning_trials_stage3.csv`):

| max_depth | Trials | Best log loss | Mean log loss |
|---|---|---|---|
| 2 | 12 | 0.55298 | 0.55316 |
| 3 | 11 | 0.55297 | 0.55311 |
| 4 | 72 | 0.55278 | 0.55294 |
| 5 | 4 | 0.55315 | 0.55339 |
| 6 | 1 | 0.55459 | 0.55459 |

- Untuned settings (trial 0): 0.55357. Best search trial: trial 69, 0.55278 (source: `tuning_trials_stage3.csv`).
- The entire search spans about 0.002 log loss. The model is **insensitive to hyperparameters** within these ranges. All 10 rerun candidates are depth 4, have `subsample` ≈ 0.52–0.58 and `learning_rate` ≈ 0.010–0.012 (source: `tuning_rerun_stage3.csv`).
- Optuna parameter-importance plot: `hyperparameter-importances.png`. [MISSING / VERIFY IN CODE: the numeric fANOVA importance values were not recorded in text; read them from the figure or `tuning_importance_stage3.html`]

### 4.4 Error analysis & interpretability

**Test-set breakdown, tuned XGBoost (seed 1)** (source: `final_test_output.txt`):

| Group | Matches | Accuracy | Log loss |
|---|---|---|---|
| Surface: Hard | 4,327 | 0.7123 | 0.5549 |
| Surface: Clay | 2,429 | 0.7131 | 0.5691 |
| Surface: Grass | 61 | 0.7705 | 0.4667 |
| Surface: Carpet | 62 | 0.7258 | 0.5579 |
| Tier: M15 | 4,353 | 0.6997 | 0.5739 |
| Tier: M25 | 2,526 | 0.7363 | 0.5338 |
| Rank gap close (\|Δlog rank\| ≤ 0.25) | 1,698 | 0.6137 | 0.6550 |
| Rank gap moderate (0.25–0.75] | 2,883 | 0.6857 | 0.5944 |
| Rank gap large (0.75–1.5] | 1,975 | 0.8071 | 0.4704 |
| Rank gap huge (> 1.5) | 323 | 0.9071 | 0.2826 |
| At least one newcomer (< 10 prior matches) | 1,479 | 0.7843 | 0.4713 |
| Both experienced (≥ 10 prior matches) | 5,400 | 0.6937 | 0.5832 |
| Confidence 50–60% | 1,743 | 0.5600 | 0.6825 |
| Confidence 60–70% | 1,679 | 0.6492 | 0.6478 |
| Confidence 70–80% | 1,608 | 0.7587 | 0.5495 |
| Confidence 80–100% | 1,849 | 0.8761 | 0.3708 |

- **Failure mode:** evenly matched players (close rank gap) are near coin-flip territory (61.4%). Most of the model's accuracy comes from mismatches.
- **Counter-intuitive finding:** matches involving a newcomer were *easier* (78.4%) than matches between experienced players (69.4%). A plausible but **untested** explanation: newcomers are often wildcards or qualifiers with low ranks who face established players, which makes these matches lopsided. [VERIFY: not analysed further]
- M25 (higher prize tier) was more predictable than M15. Grass and Carpet groups are too small (≈ 60 matches) for reliable conclusions.
- Accuracy rises monotonically with model confidence (56.0% → 87.6%), which is consistent with good calibration.

**Feature importance** (XGBoost total gain, % of total; stage 3 + warm-up, untuned settings, validation run; source: `XGBoost.py` output, session log): `elo_diff` 46.3, `rank_log_diff` 12.7, `points_log_diff` 12.1, `surf_elo_diff` 7.1, `b_matches` 4.4, `a_matches` 4.2, `a_age` 1.6, `b_age` 1.4, `a_elo` 1.3, `age_diff` 1.2; all context features (surface, tier, round, home, handedness, unranked) ≤ 0.2 each.
- Before warm-up, `rank_log_diff` (36.4%) and `points_log_diff` (26.6%) led and `elo_diff` had 13.4%. Warm-up made Elo the dominant signal.
- [MISSING / VERIFY IN CODE: feature importance of the final tuned 616-tree model was not computed; SHAP values were not computed]

### 4.5 Statistical significance (paired bootstrap on the test set)

**Method** (source: `significance_test.py`): the predictions of the final models on the 6,879 test matches were resampled with replacement **B = 2,000** times (resampling seed 0). The same resampled matches were used for every model, so each comparison is **paired**. For NN and XGBoost, each metric is the mean over the 3 seeds, as in Section 4.1. 95% CIs are percentile intervals. The two-sided bootstrap p-value is p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)), floored at 1/B = 0.0005. **Holm–Bonferroni** correction was applied across all 30 comparisons; with B = 2,000 and 30 tests, the smallest attainable Holm-adjusted p is 0.015, so "Holm p = 0.015" means **p ≤ 0.015** (the true value may be smaller). The refit predictions reproduced `final_test_results.csv` exactly (max difference 0.000000).

**95% bootstrap CIs per model** (source: `significance_model_cis.csv`):

| Model | Accuracy [95% CI] | Log loss [95% CI] | Brier [95% CI] | ROC-AUC [95% CI] |
|---|---|---|---|---|
| Constant 0.5 | 0.4989 [0.4863, 0.5105] | 0.6931 | 0.2500 | 0.5000 |
| Higher-ranked wins | 0.6898 [0.6784, 0.7004] | — | — | — |
| Higher-Elo wins | 0.6896 [0.6786, 0.7005] | — | — | — |
| LR rank only | 0.6893 [0.6779, 0.7000] | 0.5875 [0.5781, 0.5975] | 0.2009 [0.1969, 0.2051] | 0.7563 [0.7445, 0.7673] |
| LR stage 3 (C=1) | 0.7034 [0.6925, 0.7141] | 0.5686 [0.5581, 0.5793] | 0.1931 [0.1887, 0.1976] | 0.7753 [0.7644, 0.7862] |
| MLP (32,) | 0.7076 [0.6973, 0.7178] | 0.5680 [0.5574, 0.5786] | 0.1926 [0.1882, 0.1971] | 0.7767 [0.7661, 0.7873] |
| XGBoost untuned | 0.7145 [0.7037, 0.7251] | 0.5591 [0.5484, 0.5697] | 0.1890 [0.1845, 0.1933] | 0.7852 [0.7750, 0.7960] |
| XGBoost tuned | 0.7137 [0.7025, 0.7245] | 0.5591 [0.5484, 0.5696] | 0.1890 [0.1845, 0.1933] | 0.7852 [0.7750, 0.7959] |

The per-model CIs overlap heavily, but this does **not** imply non-significance. The paired differences below are the correct comparison, because all models are scored on the same matches.

**Paired differences, A − B** (log loss/Brier: negative = A better; accuracy/AUC: positive = A better; source: `significance_results.csv`):

| A vs B | Metric | Δ (A − B) | 95% CI | p | Holm p | Significant (Holm, 5%) |
|---|---|---|---|---|---|---|
| XGB tuned vs XGB untuned | Accuracy | −0.0008 | [−0.0023, +0.0008] | 0.353 | 1.000 | No |
| | Log loss | −0.0000 | [−0.0005, +0.0005] | 0.915 | 1.000 | No |
| | Brier | −0.0000 | [−0.0002, +0.0002] | 0.978 | 1.000 | No |
| | AUC | +0.0000 | [−0.0005, +0.0005] | 0.989 | 1.000 | No |
| XGB tuned vs MLP | Accuracy | +0.0062 | [+0.0013, +0.0110] | 0.013 | 0.117 | No |
| | Log loss | −0.0089 | [−0.0115, −0.0063] | < 0.001 | ≤ 0.015 | **Yes** |
| | Brier | −0.0036 | [−0.0047, −0.0025] | < 0.001 | ≤ 0.015 | **Yes** |
| | AUC | +0.0085 | [+0.0059, +0.0112] | < 0.001 | ≤ 0.015 | **Yes** |
| XGB tuned vs LR stage 3 | Accuracy | +0.0103 | [+0.0049, +0.0158] | < 0.001 | ≤ 0.015 | **Yes** |
| | Log loss | −0.0095 | [−0.0123, −0.0067] | < 0.001 | ≤ 0.015 | **Yes** |
| | Brier | −0.0041 | [−0.0053, −0.0029] | < 0.001 | ≤ 0.015 | **Yes** |
| | AUC | +0.0099 | [+0.0071, +0.0129] | < 0.001 | ≤ 0.015 | **Yes** |
| XGB tuned vs LR rank only | Accuracy | +0.0244 | [+0.0158, +0.0328] | < 0.001 | ≤ 0.015 | **Yes** |
| | Log loss | −0.0284 | [−0.0343, −0.0228] | < 0.001 | ≤ 0.015 | **Yes** |
| | Brier | −0.0118 | [−0.0143, −0.0096] | < 0.001 | ≤ 0.015 | **Yes** |
| | AUC | +0.0289 | [+0.0232, +0.0351] | < 0.001 | ≤ 0.015 | **Yes** |
| XGB tuned vs higher-ranked wins | Accuracy | +0.0239 | [+0.0154, +0.0325] | < 0.001 | ≤ 0.015 | **Yes** |
| XGB tuned vs higher-Elo wins | Accuracy | +0.0241 | [+0.0177, +0.0307] | < 0.001 | ≤ 0.015 | **Yes** |
| XGB untuned vs MLP | Accuracy | +0.0069 | [+0.0021, +0.0118] | 0.006 | 0.060 | No |
| | Log loss | −0.0089 | [−0.0115, −0.0061] | < 0.001 | ≤ 0.015 | **Yes** |
| | Brier | −0.0036 | [−0.0047, −0.0025] | < 0.001 | ≤ 0.015 | **Yes** |
| | AUC | +0.0085 | [+0.0058, +0.0112] | < 0.001 | ≤ 0.015 | **Yes** |
| MLP vs LR stage 3 | Accuracy | +0.0041 | [−0.0009, +0.0089] | 0.101 | 0.808 | No |
| | Log loss | −0.0006 | [−0.0030, +0.0017] | 0.610 | 1.000 | No |
| | Brier | −0.0005 | [−0.0015, +0.0005] | 0.331 | 1.000 | No |
| | AUC | +0.0014 | [−0.0011, +0.0039] | 0.249 | 1.000 | No |
| LR stage 3 vs LR rank only | Accuracy | +0.0141 | [+0.0060, +0.0225] | 0.001 | ≤ 0.015 | **Yes** |
| | Log loss | −0.0189 | [−0.0236, −0.0142] | < 0.001 | ≤ 0.015 | **Yes** |
| | Brier | −0.0077 | [−0.0098, −0.0058] | < 0.001 | ≤ 0.015 | **Yes** |
| | AUC | +0.0190 | [+0.0140, +0.0241] | < 0.001 | ≤ 0.015 | **Yes** |

**Interpretation:**
- XGBoost (tuned or untuned) is significantly better than every baseline on every probabilistic metric, and significantly more accurate than the rules, rank-only LR and stage-3 LR.
- Against the MLP, XGBoost's advantage lies in **probability quality** (log loss, Brier, AUC). The 0.6–0.7-point accuracy gain is nominally significant (uncorrected p = 0.013 / 0.006) but **not after Holm correction**.
- **Tuning had no significant effect** on any metric.
- **The MLP is not significantly different from stage-3 LR** on any metric: the extra non-linearity of a small neural network gave no measurable benefit, whereas the trees did.
- **Stage-3 LR significantly beats rank-only LR.** The engineered features (mainly Elo) improve even a linear model.
- Each model's test accuracy is uncertain by about ±1.1 points (95% CI half-width).
- Caveat: the bootstrap treats matches as independent. Matches share players and tournaments, so the CIs may be somewhat too narrow (see Section 5). McNemar and DeLong tests were not run.

---

## 5. Design Rationale, Limitations & Future Work

- *Methodological Decisions & Trade-offs:*
  - **Random A/B assignment instead of winner/loser columns:** avoids a trivially leaking label structure and makes the task symmetric. Alternative rejected: training on winner/loser rows (the team's earlier files had this leak).
  - **Chronological split instead of random k-fold CV:** prevents using future matches to predict past ones and mimics deployment. Trade-off: a single validation year, with no variance estimate across folds.
  - **Log loss as the primary selection metric** (not accuracy): it is a proper scoring rule, sensitive to calibration and less noisy than thresholded accuracy.
  - **Log-transforming rank and points:** a rank difference of 1 vs 10 matters far more than 501 vs 510. This matters for LR/NN; trees are invariant to it.
  - **Unranked handled by "worst + 1" plus a flag** rather than dropping rows, which keeps all matches and lets the model learn a separate effect.
  - **Removing `hand_unknown` and height** despite their predictive value, after verifying that they come from a 2026 snapshot and that missingness correlates with the outcome. Left-handedness was kept.
  - **Elo with the FiveThirtyEight-style decaying K-factor:** new players' ratings move quickly. Surface-specific Elo was added because surfaces favor different players. Elo parameters were taken from the literature, not tuned (to save time and avoid more validation overfitting).
  - **Elo warm-up on 2020–2022** to avoid every player starting at 1500 in 2023. Warm-up rows are used only for the rating state, never as samples.
  - **Fixed one-hot category list** so all splits have identical columns.
  - **Ablation by stages** (1 → 2 → 3) to attribute gains to feature groups.
  - **XGBoost over deep learning as the main model:** suited to tabular data. A small MLP was included as a baseline and did not beat it.
  - **Optuna TPE instead of grid search:** handles a 6-dimensional mixed search space efficiently. The rerun with fresh seeds and the "simplest among ties" rule guard against choosing a lucky trial. Running on the GPU was ~7× faster per fit.
  - **Final refit on train + validation with a fixed tree count:** uses 2025 data, which is closest in time to 2026, and avoids early-stopping on test.
  - **Test set used exactly once.** Both tuned and untuned XGBoost were reported, even though tuning did not help.
- *Threats to Validity & Limitations:*
  - **Single test period:** 2026 data only covers Jan–Jun (6,879 matches). Results may not generalize to a full season or to other tiers (Challenger, ATP Tour, women's ITF).
  - **Significance testing is limited to a match-level paired bootstrap on one test period.** It treats the 6,879 test matches as independent. Matches share players and tournaments, so this may understate uncertainty (a cluster bootstrap by tournament or player would be more conservative). It measures uncertainty from the sample of test matches only, not from seed choice, refitting or other time periods. The 0.6–0.7-point accuracy gain of XGBoost over the MLP is not significant after Holm correction.
  - **Validation used both for early stopping and tuning.** Validation scores are optimistic. The test results are the unbiased estimate.
  - **Residual leakage risk:** the `ioc` (nationality) and `hand` fields also come from the player file. They are assumed stable but were not verified as match-day values. Ranking is pre-tournament, so it does not reflect results earlier in the same tournament (Elo does).
  - **Elo order within a tournament:** matches of the same round in the same tournament are processed in file order. This does not leak information (each match only uses earlier rounds' results), but players in parallel tournaments in the same week are processed tournament by tournament.
  - **Elo hyperparameters not tuned;** no inactivity decay; no margin-of-victory weighting; the warm-up covers only 3 years and only futures (players' Challenger/ATP matches are not included in their Elo).
  - **Data-quality limits:** Sackmann futures data has growing missingness for player attributes in recent years. Raw data contained implausible heights (e.g. 3 cm, 13 cm); this did not matter because height was excluded. Retirements are treated as normal wins.
  - **Small sub-groups:** Grass and Carpet (≈ 60 test matches each).
  - **Single-feature-set tuning:** hyperparameters were tuned only for stage 3. Baselines got lighter tuning (LR: C; MLP: 9-cell grid) than XGBoost (100 trials), although tuning made no difference for XGBoost anyway.
  - **Compute:** a single laptop GPU. NN and LR were trained on the CPU.
- *Future Work* (discussed during the project):
  - Cluster bootstrap (resampling tournaments or players instead of matches), plus McNemar (accuracy) and DeLong (AUC) tests as cross-checks of the paired bootstrap.
  - SHAP analysis and feature importance of the final tuned model; report charts (feature importance bar chart, accuracy by rank gap, ROC curves).
  - Tune the Elo K-factor/initial rating, and add inactivity decay or a blended overall/surface Elo.
  - Add recent-form features (win rate over the last N matches), head-to-head record, fatigue (matches in the last 7/14 days, sets played earlier in the tournament), and Challenger/ATP-level matches to the Elo history.
  - Compare predictions to bookmaker odds (calibration vs implied market probabilities).
  - Longer warm-up period; evaluate on the full 2026 season once it is available.

---

## 6. Codebase Map for Verification

All paths are relative to the repository root (https://github.com/FaizKhan0/COMP-379-Project, branch `sean_changes`, PR #1). The generated CSVs (`final_*.csv`) are **not** committed (gitignored). Run `DATA_CSV_GENERATOR.py` to recreate them.

| Purpose | File |
|---|---|
| Raw data (2023–2026) | `atp_matches_futures_2023.csv`, `atp_matches_futures_2024.csv`, `atp_matches_futures_2025.csv`, `Tennis matches_2026.csv` |
| Data prep, cleaning, all features, Elo + warm-up, A/B swap, time split | `DATA_CSV_GENERATOR.py` → writes `final_train.csv`, `final_validation.csv`, `final_test.csv` |
| Feature lists per stage, data loader | `features.py` |
| Evaluation (accuracy, log loss, Brier, AUC, confusion matrix, quantile calibration + plot) | `EVAL.py` |
| Elo sanity checks | `elo_sanity_check.py` |
| XGBoost development / feature-stage ablation / feature importance (validation) | `XGBoost.py` (currently set to stage 3 with tuned settings) |
| Baselines on validation | `baseline.py` |
| MLP grid on validation | `neuralnet.py` |
| Optuna tuning | `tune_xgboost_optuna.py` → `best_params_stage3.json`, `tuning_trials_stage3.csv`, `tuning_rerun_stage3.csv` |
| Final test run (all models, once) | `final_test.py` → `final_test_results.csv`, `final_test_output.txt` |
| Paired bootstrap significance test (test set) | `significance_test.py` → `significance_model_cis.csv`, `significance_results.csv`, `test_predictions.csv` (cached test predictions of every model and seed) |
| Figures: test calibration | `calibration_FINAL_{Constant_0.5, LR_rank_only, LR_stage_3, NN_(32,), XGBoost_untuned, XGBoost_tuned}_-_test.png` |
| Figures: tuning | `optimization-history-plot.png`, `hyperparameter-importances.png` |
| Project summary + validation ablation table | `README.md` |
| **Superseded / do not use** | `Spilt2023-2026.py`, `split2026.py`, `tennis dummy.py`, `tennis_train.csv`, `tennis_validation.csv`, `tennis_test.csv` (earlier team files; the `tennis_*.csv` splits contain the winner/loser label leak) |

Not in the repo (local only): the validation calibration plots (`calibration_*_-_validation.png`; the stage-3 one is the run *without* warm-up, and no plot was saved for stage 3 + warm-up), the interactive Optuna HTML plots, the Optuna SQLite study (`xgb_stage3_warmup_v1.db`), an unused grid-tuning draft (`XGBOOST_TUNEing.py`) and the GPU timing scratch script. The validation console outputs of `baseline.py`, `neuralnet.py` and `XGBoost.py` (ablation runs) were not saved to files.

---

## 7. Instructions for the Paper-Writing Agent

- Use a formal, objective academic tone suitable for a university ML research paper.
- Treat all numbers and verified repo findings above as strict ground truth. NEVER fabricate citations, p-values, confidence intervals or missing metrics.
- Explicitly alert the user if a detail needed for a section (e.g. an ablation, baseline score, dataset citation or significance test) is missing from this context file.
- Report test-set numbers (Section 4.1) as the headline results. Present validation numbers (4.2–4.3) only as model-selection / ablation evidence and label them as validation.
- Do not describe tuning as having improved performance: on test, tuned and untuned XGBoost were equivalent.
- Call a difference "statistically significant" only where Section 4.5 marks it significant after Holm correction. Report the uncorrected p-value of 0.0005 as "p < 0.001" and Holm p = 0.015 as "Holm-adjusted p ≤ 0.015" (these are bootstrap resolution limits, not exact values). Describe all other differences, e.g. XGBoost vs MLP accuracy and MLP vs LR, as not significant. Mention that the bootstrap assumes independent matches.
- Keep the A/B symmetric framing and the leakage audit (Section 2) prominent. They are core methodological contributions.

---

## 8. Not Done / Out of Scope

- **Statistical significance tests:** only a match-level paired bootstrap on the test set (Section 4.5). **Not done:** McNemar and DeLong tests, cluster bootstrap by tournament/player, significance tests on the validation-set ablations (the stage 1→2→3 gains have no CIs), and tests on the subgroup breakdowns in Section 4.4.
- **Cross-validation:** none. There is a single chronological train/validation/test split and no rolling-origin (walk-forward) evaluation.
- **Interpretability:** no SHAP or permutation importance. Gain-based importance was computed only for the untuned validation model, not for the final tuned model.
- **Figures not produced:** ROC curves, feature-importance chart, accuracy-by-rank-gap chart, calibration plot for stage 3 + warm-up on validation.
- **Ablations not run:** removing individual features within a stage (e.g. Elo only without surface Elo, without `matches`); stage-3 features without the rank/points features; Elo-only LR; different warm-up lengths; tuned hyperparameters for stages 1–2; dropping or modelling retirements separately.
- **Elo variants not explored:** K-factor constants, initial rating, inactivity decay, margin of victory, cross-tier (Challenger/ATP) history.
- **Features not tried:** recent form, head-to-head, fatigue/scheduling, betting odds, tournament-specific effects, player IDs/embeddings. Height and `hand_unknown` were deliberately excluded (leakage).
- **Models not tried:** LightGBM, CatBoost, random forest, Bradley–Terry / paired-comparison models, deeper or tuned neural networks (only a 9-cell MLP grid), calibration post-processing (Platt/isotonic).
- **Hyperparameter ranges not explored:** `max_depth` > 6, `learning_rate` < 0.01 or > 0.1, `gamma`, `reg_alpha`, `max_bin`, `colsample_bylevel/bynode`, `scale_pos_weight` (not needed, classes balanced). LR: only C ∈ {0.01, 0.1, 1, 10}, L2 only. MLP: only `learning_rate_init` = 0.001, 3 architectures, 3 alpha values.
- **Datasets not tried:** women's ITF (W15/W25), Challenger, ATP Tour, years before 2020, the full 2026 season.
- **Not recorded:** raw row counts before cleaning, walkover counts, total tuning time, plotly version, the numeric value used to fill unranked ranks.

---

## 9. Citation & Verification Protocol

- Never invent a citation. If a claim needs a source, write [CITATION NEEDED: description]. Placeholders already identified in this file:
  - [CITATION NEEDED: Jeff Sackmann, `tennis_atp` dataset, GitHub, CC BY-NC-SA 4.0]
  - [CITATION NEEDED: Aneeshers/tennis-sackmann-archive (archival mirror used for 2020–2022)]
  - [CITATION NEEDED: Chen & Guestrin (2016), XGBoost: A Scalable Tree Boosting System]
  - [CITATION NEEDED: Elo rating system (Elo 1978)]
  - [CITATION NEEDED: FiveThirtyEight tennis Elo methodology / K-factor 250/(n+5)^0.4]
  - [CITATION NEEDED: Akiba et al. (2019), Optuna; Bergstra et al. (2011), TPE]
  - [CITATION NEEDED: Pedregosa et al. (2011), scikit-learn]
  - [CITATION NEEDED: Brier (1950) / proper scoring rules; Niculescu-Mizil & Caruana (2005) on calibration]
  - [CITATION NEEDED: prior tennis match-prediction literature, e.g. Kovalchik (2016)]
  - [CITATION NEEDED: ITF World Tennis Tour M15/M25 structure]
- Every number in Section 4 carries an inline source. "Session log" means console output captured during development but not saved in the repo. Treat these as verified for this context file, and regenerate them by re-running the named script if an auditable file is needed.
- Items tagged [MISSING / VERIFY IN CODE] or [VERIFY] must not be filled in by estimation.
- Accuracy takes priority over completeness: if a detail cannot be verified, flag it rather than estimating.
