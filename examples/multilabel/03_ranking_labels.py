"""Inspect ranking errors even when the predicted scores are uncalibrated."""

from permetrics import MultiLabelMetric

# Rows are documents and columns are candidate tags. A 1 in actual marks a relevant tag.
actual = [[1, 0, 1], [0, 1, 0], [0, 0, 0]]
scores = [[2.3, 0.9, -0.5], [0.8, 0.8, 0.1], [-1.0, -0.2, -2.0]]
metric = MultiLabelMetric(actual, scores)

# The first document needs all three ranked tags to recover both relevant ones, so its coverage is 3.
# The last weight is zero to exclude the document with no relevant tags from the weighted ranking loss.
print(metric.get_metrics_by_list_names(["LRAP", "LRL", "CE", "OE"]))
print(metric.get_metrics_by_dict({"P": {"k": 2}, "R": {"k": 2}, "NDCG": {"k": 2}}))
print("Coverage per sample", metric.CE(multi_output="raw_values"))  # [3. 2. 0.]
print("Ranking loss with sample weights", metric.LRL(sample_weight=[2, 1, 0]))
