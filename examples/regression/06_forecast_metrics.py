"""Evaluate point forecasts and a high quantile for the same demand series."""

# Each position is daily demand. The point forecast misses by 1, 1, 2 and 1 units over a total demand of 14.
# WAPE is 5/14 despite zero demand on day one. At alpha 0.9 the pinball loss penalizes underprediction more heavily.
from permetrics import RegressionMetric


actual = [0, 2, 4, 8]
point = RegressionMetric(y_true=actual, y_pred=[1, 1, 2, 7])
print(point.get_metrics_by_list_names(["RMSLE", "WAPE", "CCC"]))

# Use the same quantile level for the forecast and for both scores.
upper = RegressionMetric(y_true=actual, y_pred=[1, 3, 5, 9])
print(upper.get_metrics_by_dict({"MPL": {"alpha": 0.9}, "D2PS": {"alpha": 0.9}}))

# Columns represent different series. WAPE is a ratio for each column.
print(RegressionMetric().WAPE([[0, 10], [4, 20]], [[1, 11], [4, 18]]))
