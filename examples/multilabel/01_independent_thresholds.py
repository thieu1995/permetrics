"""Distinguish a missing label from a ranking error."""

from permetrics import MultiLabelMetric

# Rows are days, columns are rain, wind and sun. Each probability is assessed independently.
# A forecast can call for rain and wind at the same time.
actual = [[1, 1, 0], [0, 0, 1]]
probabilities = [[0.9, 0.4, 0.1], [0.2, 0.1, 0.8]]
metric = MultiLabelMetric(actual, probabilities, labels=["rain", "wind", "sun"])

# Wind ranks above sun but falls below 0.5 on day one. This costs one of six label decisions despite perfect LRAP.
print("Exact match", metric.AS())  # 0.5
print("Hamming loss", metric.HML())  # 1/6
print("F1 by label", metric.F1S(average=None))
print("Ranking precision", metric.LRAP())  # 1.0

# In practice, choose thresholds on separate validation data.
cutoffs = [0.5, 0.4, 0.5]
print("Exact match at custom thresholds", metric.AS(threshold=cutoffs))  # 1.0
print("Default thresholds unchanged", metric.AS())  # 0.5
print(metric.get_metrics_by_list_names(["BCE", "BSL", "APS", "AUC"]))
