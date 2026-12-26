"""Estimate return from rewards and probabilities of the observed discrete actions."""

from permetrics import ReinforcementMetric

# Each row is a logged episode. Each probability refers to the action actually taken at that step.
metric = ReinforcementMetric(
    [[1, 2], [3, 4]], gamma=0.5,
    behavior_probs=[[0.5, 1], [1, 1]],
    target_probs=[[1, 0.5], [0.5, 1]],
)

# For episode one the two target/behavior ratios are 2 and 0.5, yielding trajectory weight 1.
# PDIS weights each reward using the ratios up to that step. ESS summarizes how concentrated the weights are.
print(metric.get_metrics_by_list_names(["TIS", "WIS", "PDIS", "WPDIS", "ESS"]))
# Equal policies give unit weights and recover the empirical discounted return.
print("WPDIS and empirical discounted return for identical policies", metric.WPDIS(target_probs=metric.behavior_probs), metric.DR())
