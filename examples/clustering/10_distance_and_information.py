"""Evaluate the same partition using features or reference labels."""

from permetrics import ClusteringMetric


# Smaller values favor the partition with the two nearest points together.
metric = ClusteringMetric(X=[[0], [1], [9], [10]])
for partition in ([0, 0, 1, 1], [0, 1, 0, 1]):
    print(metric.get_metrics_by_dict({
        "CI": {"y_pred": partition},
        "MRI": {"y_pred": partition},
        "GPI": {"y_pred": partition},
    }))

# Relabeling the same partition leaves variation of information at zero.
external = ClusteringMetric(y_true=["A", "A", "B", "B"], y_pred=[1, 1, 0, 0])
print(external.VIS())  # 0 bits
print(external.variation_of_information_score(y_pred=[0, 1, 0, 1]))  # 2 bits
