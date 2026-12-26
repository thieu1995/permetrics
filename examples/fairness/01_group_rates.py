"""Compare the same binary decisions using selection and error rates."""

from permetrics import FairnessMetric

# Each row of data is one application. A true 1 denotes eligibility and a predicted 1 denotes approval.
metric = FairnessMetric(
    [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
    sensitive_features=["a"] * 4 + ["b"] * 4,
)

# Group a receives 2 approvals out of 4 and group b receives 3. The demographic parity gap is 0.25.
# Inspect the group counts before interpreting gaps. These tiny groups only illustrate the arithmetic.
print(metric.get_metrics_by_list_names(["DPD", "DPR", "EOD", "EODDS", "AAOD"]))
for group, rates in metric.group_metrics().items():
    print("Group and rates", group, rates)
print(metric.get_metrics_by_list_names(["ACCD", "PPD", "NPVD", "TI"]))
