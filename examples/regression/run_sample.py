#!/usr/bin/env python
# Created by "Thieu" at 19:16, 24/06/2026 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

# Compare normalizations on short demand series. A constant target has no spread.
# A zero scale gives zero for a perfect forecast and uses the configured fallback for a nonzero error.
from permetrics import RegressionMetric

evaluator = RegressionMetric()

test_cases = [
    (480, 500),
    ([480, ], 500),
    ([10.0, 20.0], [10.0, 20.0]),
    ([100.0], [90.0]),
    ([0.0, 0.0], [0.0, 0.0]),
    ([0.0], [10.0]),
    ([10.0], [0.0]),
    ([-5.0], [5.0]),
    ([1e-9], [0.0]),
    ([[500, 20]], [[480, 10]]),
    ([[10, 100], [20, 200]], [[10, 90], [20, 110]]),
    ([[1e-9, 100], [20, 200]], [[10, 90], [20, 110]]),
]

for y_true, y_pred in test_cases:
    print("Actual and forecast", y_true, y_pred)
    for scale in ("mean", "range", "std", "iqr"):
        # A sentinel of -1 distinguishes a zero scale from a perfect prediction.
        print(scale, evaluator.NRMSE(y_true, y_pred, normalization=scale, finite_value=-1))
