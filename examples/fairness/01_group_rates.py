"""Compare the same binary decisions using selection and error rates."""

from permetrics import FairnessMetric


metric = FairnessMetric(
    [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
    sensitive_features=["a"] * 4 + ["b"] * 4,
)
print(metric.get_metrics_by_list_names(["DPD", "DPR", "EOD", "EODDS", "AAOD"]))
for group, rates in metric.group_metrics().items():
    print(group, rates)
print(metric.get_metrics_by_list_names(["ACCD", "PPD", "NPVD", "TI"]))
