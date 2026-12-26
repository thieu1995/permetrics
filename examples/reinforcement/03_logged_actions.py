"""Estimate return from rewards and probabilities of the observed discrete actions."""

from permetrics import ReinforcementMetric


metric = ReinforcementMetric(
    [[1, 2], [3, 4]], gamma=0.5,
    behavior_probs=[[0.5, 1], [1, 1]],
    target_probs=[[1, 0.5], [0.5, 1]],
)
print(metric.get_metrics_by_list_names(["TIS", "WIS", "PDIS", "WPDIS", "ESS"]))
# Equal policies give unit weights and recover the empirical discounted return.
print(metric.WPDIS(target_probs=metric.behavior_probs), metric.DR())
