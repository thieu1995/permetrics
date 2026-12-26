"""Compare forecasts for two products launched on different dates."""

from permetrics import ForecastingMetric

# Predict demand for two products over the next two days. The first product has no sales before launch.
# Rows are days, columns are products. Preserve zeros after the first sale.
metric = ForecastingMetric(
    y_train=[[0, 3], [0, 1], [1, 0], [3, 2], [2, 5]],
    y_true=[[3, 5], [2, 8]],
    y_pred=[[4, 3], [1, 7]],
    horizon_weight=[2, 1],
)

# Horizon weights [2, 1] count day one twice. Series weights [300, 100] later give product one 75% of the total.
print("WAPE per product", metric.WAPE())
print("RMSSE per product", metric.RMSSE(trim_leading_zeros=True))

# Relative weights could come from historical revenue for the two products.
print("Revenue-weighted RMSSE", metric.WRMSSE(series_weight=[300, 100], trim_leading_zeros=True))
