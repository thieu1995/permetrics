#!/usr/bin/env python
# Created by "Thieu" at 14:13, 03/08/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Compare a perfect detector, a reversed detector, two constant baselines and a random detector.
# Gini is twice ROC area minus one. Perfect ordering gives 1 and reversed ordering gives -1.
import numpy as np
from permetrics.classification import ClassificationMetric

rng = np.random.default_rng(42)
y_true = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0])

t1 = [
    y_true.copy(),
    1 - y_true,
    np.zeros(len(y_true)),
    np.ones(len(y_true)),
    rng.integers(0, 2, len(y_true))
]
for idx in range(len(t1)):
    evaluator = ClassificationMetric(y_true, t1[idx])
    print(("Perfect", "Wrong", "All zero", "All one", "Random")[idx], evaluator.gini_index())
