"""Evaluate predictive medians and two nested central intervals."""

import numpy as np

from permetrics import ForecastingMetric

# Each row covers one day. Columns give the 5th, 10th, 50th, 90th and 95th percentiles.
grid = np.array([[0, 2, 4, 5, 6], [1, 3, 6, 7, 9], [4, 5, 7, 8, 9]])
metric = ForecastingMetric(
    y_train=[1, 3, 2, 4], y_true=[3, 7, 10], y_pred=grid,
    quantiles=[0.05, 0.1, 0.5, 0.9, 0.95],
)

# The last observation is 10, above both upper bounds of 9. Both intervals therefore cover two of three days.
print(metric.get_metrics_by_list_names(["MQL", "MWQL", "QCE", "WIS"]))
for position, alpha in enumerate([0.1, 0.2]):
    bounds = {"lower": grid[:, position], "upper": grid[:, -1 - position]}
    print("Nominal coverage", 1 - alpha, "observed", metric.PICP(**bounds))
    print("Interval score", metric.IS(alpha=alpha, **bounds))
    print("Scaled interval score", metric.MSIS(alpha=alpha, **bounds))
