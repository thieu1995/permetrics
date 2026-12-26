"""Compare ensembles with different member counts and a Gaussian model."""

from permetrics import ForecastingMetric

# Rows are forecast dates. Columns are possible outcomes for a date, with three draws versus two in the benchmark.
metric = ForecastingMetric(
    y_true=[12, 14, 11],
    y_pred=[[10, 11, 12], [12, 13, 14], [10, 11, 13]],
    y_benchmark=[[9, 10], [10, 12], [9, 12]],
)

# Lower CRPS means a better distributional forecast. Positive CRPSS means improvement over the benchmark.
# In the Gaussian forecast each sigma is the predicted standard deviation for the corresponding date.
print("Empirical CRPS", metric.CRPS())
print("Skill versus reference", metric.CRPSS())
# Use the fair estimator when members are independent draws from a forecast distribution.
print("Fair CRPS", metric.CRPS(fair=True))

gaussian = ForecastingMetric(metric.y_true, [11, 13, 11], sigma=[1.0, 1.5, 1.0])
print(gaussian.get_metrics_by_list_names(["GCRPS", "NLL"]))
