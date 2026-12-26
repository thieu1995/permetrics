#!/usr/bin/env python
# Created by "Thieu" at 00:00, 26/06/2026 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Compare the confusion matrix against scikit-learn, then compare hard and smoothed training targets.
# The first example has six observations and four correct predictions on the diagonal.
import warnings

import numpy as np
from sklearn.metrics import confusion_matrix
from permetrics import ClassificationMetric
from permetrics.utils.classifier_util import calculate_confusion_matrix


y_true = [2, 0, 2, 2, 0, 1]
y_pred = [0, 0, 2, 2, 0, 2]
t1 = confusion_matrix(y_true, y_pred)
t2 = calculate_confusion_matrix(y_true, y_pred)
print(t1, t2)


y_true = ["cat", "ant", "cat", "cat", "ant", "bird"]
y_pred = ["ant", "ant", "cat", "cat", "ant", "cat"]
t1 = confusion_matrix(y_true, y_pred, labels=["bird", "cat"], normalize="true")
t2 = calculate_confusion_matrix(y_true, y_pred, labels=["bird", "cat"], normalize="true")
print(t1, t2)


# ==============================================================================
# SCENARIO 1: Standard Discrete Targets (Hard Labels)
# y_pred expects a 2D matrix of forecasted class probabilities
# ==============================================================================
print("--- 1. STANDARD HARD TARGETS ---")

y_true_hard = [0, 1, 2]
y_pred_prob = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]]

cm_hard = ClassificationMetric(y_true_hard, y_pred_prob)
print(f"Standard CEL : {cm_hard.CEL()}")

# ==============================================================================
# SCENARIO 2: Label Smoothing Regularization (Soft Targets)
# y_true is passed directly as a smoothed probability matrix
# ==============================================================================
print("\n--- 2. LABEL SMOOTHED SOFT TARGETS ---")

y_true_soft = [[0.90, 0.05, 0.05], [0.05, 0.90, 0.05], [0.10, 0.10, 0.80]]

cm_soft = ClassificationMetric(y_true_soft, y_pred_prob)
print(f"Smoothed CEL : {cm_soft.CEL()}")


binary_label_cases = {
    # # --- NORMAL CASES ---
    "normal_perfect": {
        "comment": "Every label is correct. Accuracy is 1.0.",
        "y_true": np.array([0, 1, 0, 1, 1, 0]),
        "y_pred": np.array([0, 1, 0, 1, 1, 0])
    },
    "normal_mixed": {
        "comment": "Standard case with mixed TP, TN, FP, FN.",
        "y_true": np.array([0, 1, 0, 1, 1, 0, 1, 0]),
        "y_pred": np.array([0, 0, 1, 1, 1, 0, 0, 1])
    },
    "imbalanced_skewed": {
        "comment": "Highly imbalanced dataset. Tests if metrics handle rare positive class.",
        "y_true": np.array([0, 0, 0, 0, 0, 0, 0, 1]),
        "y_pred": np.array([0, 0, 0, 0, 0, 0, 0, 0])
    },

    "string_labels": {
        "comment": "Check if your library handles text/string labels like sklearn.",
        "y_true": np.array(["cat", "dog", "dog", "cat"]),
        "y_pred": np.array(["cat", "cat", "dog", "cat"])
    },
    # "mix_string_labels": {
    #     "comment": "Check if your library handles text/string labels like sklearn.",
    #     "y_true": np.array(["cat", "dog", "dog", "cat"]),
    #     "y_pred": np.array([0, 0, 1, 1])
    # },

    # --- EDGE CASES ---
    "all_zeros": {
        "comment": "No positive samples in true labels. Recall denominator is 0.",
        "y_true": np.array([0, 0, 0, 0]),
        "y_pred": np.array([0, 0, 0, 0])
    },
    "all_ones": {
        "comment": "No negative samples in true labels.",
        "y_true": np.array([1, 1, 1, 1]),
        "y_pred": np.array([1, 1, 1, 1])
    },
    "zero_predicted_positive": {
        "comment": "Model predicts NO positives. Precision denominator is 0.",
        "y_true": np.array([0, 1, 0, 1]),
        "y_pred": np.array([0, 0, 0, 0])
    },
    "zero_predicted_negative": {
        "comment": "Model predicts ONLY positives. Specificity denominator is 0.",
        "y_true": np.array([0, 1, 0, 1]),
        "y_pred": np.array([1, 1, 1, 1])
    },
    "completely_wrong": {
        "comment": "Inverted predictions. Accuracy and F1 should be 0.0.",
        "y_true": np.array([0, 1, 0, 1]),
        "y_pred": np.array([1, 0, 1, 0])
    },
    "single_element": {
        "comment": "Minimum possible array size.",
        "y_true": [1],
        "y_pred": [1]
    }
}

binary_prob_cases = {
    # --- NORMAL CASES ---
    # "prob_normal": {
    #     "comment": "Standard probabilities. Good for Log Loss and ROC-AUC.",
    #     "y_true": np.array([0, 0, 1, 1]),
    #     "y_score": np.array([0.1, 0.4, 0.35, 0.8])
    # },

    "prob_normal_2D": {
        "comment": "Standard probabilities. Good for Log Loss and ROC-AUC.",
        "y_true": np.array([0, 0, 1, 1]),
        "y_score": np.array([[0.9, 0.1], [0.6, 0.4], [0.65, 0.35], [0.2, 0.8]])
    },

    # --- EDGE CASES ---
    "prob_perfect": {
        "comment": "Perfect confidence. Log loss should be 0.0.",
        "y_true": np.array([0, 1, 0, 1]),
        "y_score": np.array([0.0, 1.0, 0.0, 1.0])
    },
    "prob_extreme_wrong": {
        "comment": "100% confident but completely wrong. Tests log(0) handling.",
        "y_true": np.array([0, 1]),
        "y_score": np.array([1.0, 0.0])  # Sklearn clips these to avoid infinity
    },
    "prob_all_constant": {
        "comment": "Model predicts same probability for all. ROC-AUC should be 0.5.",
        "y_true": np.array([0, 0, 1, 1]),
        "y_score": np.array([0.5, 0.5, 0.5, 0.5])
    },
    "prob_single_class_true": {
        "comment": "All observations are positive. Compare the probability losses for this subset.",
        "y_true": np.array([1, 1, 1]),
        "y_score": np.array([0.9, 0.8, 0.7])
    }
}

multiclass_label_cases = {
    # --- NORMAL CASES ---
    "multiclass_normal": {
        "comment": "Standard 3-class problem with mixed performance.",
        "y_true": np.array([0, 1, 2, 0, 1, 2, 0, 1, 2]),
        "y_pred": np.array([0, 2, 2, 0, 1, 1, 0, 1, 2])
    },

    # --- EDGE CASES ---
    "missing_class_in_pred": {
        "comment": "Class 2 exists in y_true but is NEVER predicted by the model.",
        "y_true": np.array([0, 1, 2, 0, 1, 2]),
        "y_pred": np.array([0, 1, 0, 0, 1, 1])
    },
    "extra_class_in_pred": {
        "comment": "Model predicts Class 3, which does NOT exist in y_true.",
        "y_true": np.array([0, 1, 2, 0, 1, 2]),
        "y_pred": np.array([0, 1, 2, 0, 3, 3])
    },
    "string_labels": {
        "comment": "Check if your library handles text/string labels like sklearn.",
        "y_true": np.array(["cat", "dog", "bird", "cat"]),
        "y_pred": np.array(["cat", "bird", "bird", "cat"])
    },
    "unseen_labels_in_test": {
        "comment": "Only a subset of global classes appear in this specific batch.",
        "y_true": np.array([1, 1, 2, 2]),
        "y_pred": np.array([1, 2, 2, 2]) # Class 0 is missing entirely from this subset
    }
}

multiclass_prob_cases = {
    # --- NORMAL CASES ---
    "multiclass_prob_normal": {
        "comment": "Standard matrix where rows sum to 1.0.",
        "y_true": np.array([0, 1, 2]),
        "y_score": np.array([
            [0.8, 0.1, 0.1], # Correct
            [0.2, 0.7, 0.1], # Correct
            [0.3, 0.4, 0.3]  # Incorrect (predicted 1, true is 2)
        ])
    },

    # --- EDGE CASES ---
    "multiclass_prob_edge_zeros": {
        "comment": "Contains absolute 0.0 and 1.0 probabilities. Hard test for Log Loss.",
        "y_true": np.array([0, 1, 2]),
        "y_score": np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],  # Completely wrong for class 1
            [0.0, 0.0, 1.0]
        ])
    }
}

## Test cases

# Compare hard decisions separately from probability forecasts.
# Accuracy counts correct labels. Cross-entropy penalizes confident mistakes.
for cases in (binary_label_cases, multiclass_label_cases):
    for name, data in cases.items():
        metric = ClassificationMetric(data["y_true"], data["y_pred"])
        with warnings.catch_warnings(record=True) as messages:
            # Show the zero-support warning once when the model invents class 3.
            warnings.filterwarnings("once", message="y_pred contains classes", category=UserWarning)
            print(name, data["comment"], "accuracy", metric.AS(), "macro F1", metric.F1S(average="macro"))
        for message in messages:
            print("Label warning", message.message)

for cases in (binary_prob_cases, multiclass_prob_cases):
    for name, data in cases.items():
        metric = ClassificationMetric(data["y_true"], data["y_score"])
        print(name, data["comment"], "cross-entropy", metric.CEL(), "KL loss", metric.KLDL())
