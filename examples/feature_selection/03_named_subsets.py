"""Preserve unused candidates in the feature universe."""

from permetrics import FeatureSelectionMetric

# Each set is one fitted subset. The full candidate list includes temperature, even though no fit selected it.
metric = FeatureSelectionMetric.from_subsets(
    [{"age", "height"}, {"age"}, {"height", "age", "weight"}],
    features=["age", "height", "weight", "temperature"],
    relevant={"height", "age"},
)

# Age has frequency 1, height 2/3 and temperature 0. F1 uses the two known relevant variables as the target.
print("Selection frequencies", dict(zip(metric.features, metric.selection_frequency().tolist())))
print(metric.get_metrics_by_list_names(["SR", "NS", "LS", "JS", "F1S"]))
