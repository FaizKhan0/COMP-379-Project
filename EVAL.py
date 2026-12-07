from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score, confusion_matrix
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

def evaluate(name, y, p):
    pred = (p >= 0.5).astype(int)
    print(f"--- {name} ---")
    print("Accuracy :", accuracy_score(y, pred)) #ACCURACY: % of matches predicted correctly
    print("Log loss :", log_loss(y, p)) #PROBABILITY LOSS: Heavily penalizes confident but wrong predictions, while rewarding confident and correct predictions. "EXCLUDE THIS METRIC FROM HIGHER RANK WINS BASELINE"
    print("Brier    :", brier_score_loss(y, p)) #BRIER SCORE: Mean squared error between predicted probabilities and actual outcomes. Average closeness of predicted probabilities to actual outcomes. Lower is better. "EXCLUDE THIS METRIC FROM HIGHER RANK WINS BASELINE"
    print("ROC-AUC  :", roc_auc_score(y, p)) #ROC-AUC: Area under the ROC curve, measuring the ability of the model to distinguish between classes. "EXCLUDE THIS METRIC FROM HIGHER RANK WINS BASELINE"
    print(confusion_matrix(y, pred)) #CONFUSION MATRIX: Table showing the counts of correct and incorrect predictions for each class.

    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile") #If the two numbers are close in in the predicted -> actual output the model is well calibrated.
    print("Calibration (predicted -> actual A-win rate):")
    for mp, fp in zip(mean_pred, frac_pos):
        print(f"  predicted {mp:.2f}  ->  actual {fp:.2f}")

    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    plt.plot(mean_pred, frac_pos, "o-", label=name)
    plt.xlabel("Predicted probability A wins")
    plt.ylabel("Actual fraction A won")
    plt.title(f"Calibration - {name}")
    plt.legend()
    plt.savefig(f"calibration_{name.replace(' ', '_')}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

# Breakdowns (where the model works and where it fails)
# Compute accuracy and log loss separately for different groups of matches:

# By surface: clay vs. hard vs. grass
# By tournament level / round: M15 vs. M25, early rounds vs. finals
# By how even the match is: close rank gap vs. big mismatch. Mismatches are easy, so close matches are the real test.
# By player experience: players with many past matches vs. newcomers (the cold-start problem)#
# By confidence: accuracy when the model is more than 70% confident vs. 50–60%

# for your report
#Headline numbers: accuracy, log loss, Brier score, ROC-AUC
#Figures: calibration curve, ROC curve, and accuracy by surface and by rank gap
#Always show the baselines next to them: a constant 50% prediction, higher rank wins, and logistic regression

#train       35905 rows  20230102 to 20241216  A won 50.2%
#validation  17870 rows  20241230 to 20251229  A won 50.5%
#test         6879 rows  20260105 to 20260601  A won 49.9%
#Higher-ranked player won (validation): 67.4% of 14114