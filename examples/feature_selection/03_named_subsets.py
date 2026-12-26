"""Preserve unused candidates in the feature universe."""

from permetrics import FeatureSelectionMetric

metric = FeatureSelectionMetric.from_subsets(
    [{"age", "height"}, {"age"}, {"height", "age", "weight"}],
    features=["age", "height", "weight", "temperature"],
    relevant={"height", "age"},
)
print(dict(zip(metric.features, metric.selection_frequency().tolist())))
print(metric.get_metrics_by_list_names(["SR", "NS", "LS", "JS", "F1S"]))
