#!/usr/bin/env python
# Created by "Thieu" at 14:25, 03/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Each integer is one of four categories. Compare the correct labels with deliberately wrong, constant and random guesses.
# The Gini score is derived from ROC area. The second case excludes the true class for every sample.
import numpy as np
from permetrics.classification import ClassificationMetric


rng = np.random.default_rng(42)
y_true = np.array([0, 1, 0, 2, 3, 1, 3, 2, 0, 1, 3, 2, 3, 1, 0, 2, 3, 1, 1, 3, 2, 0])
y_pred_rand = (y_true + rng.integers(1, 4, len(y_true))) % 4
t1 = [
    y_true.copy(),
    y_pred_rand,
    np.zeros(len(y_true)),
    np.ones(len(y_true)),
    rng.integers(0, 4, len(y_true))
]
for idx in range(len(t1)):
    evaluator = ClassificationMetric(y_true, t1[idx])
    print(("Perfect", "Wrong", "All zero", "All one", "Random")[idx], evaluator.gini_index())
