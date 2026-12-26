"""Compare a two-step forecast with a seasonal naive benchmark."""

import numpy as np

from permetrics import ForecastingMetric

# Values are weekly sales. Two alternating seasons make the observation two weeks ago the naive forecast.
# Alternate high and low seasons. Only observations up to the origin enter the scale.
history = np.array([4, 10, 6, 12, 8, 14])
metric = ForecastingMetric(
    y_train=history, m=2, y_true=[10, 16], y_pred=[9, 15],
    y_benchmark=history[-2:],
)

# Both forecasts miss by one unit. Seasonal differences in the training series are two, so MASE is 0.5.
print(metric.get_metrics_by_list_names(["MAE", "RMSE", "MASE", "RMSSE", "MDA"]))
print(metric.get_metrics_by_dict({"RMAE": None, "MSESS": None, "OWA": None}))

# Score a second model on the same horizon without changing the saved forecasts.
print("Alternative model, weighted MAE", round(metric.MAE(y_pred=[11, 12], horizon_weight=[3, 1]), 4))
