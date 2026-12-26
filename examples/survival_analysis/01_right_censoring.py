"""The second subject leaves follow-up at time two without an observed event."""

from permetrics import SurvivalAnalysisMetric


metric = SurvivalAnalysisMetric(
    [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
    times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
)
print(metric.get_metrics_by_list_names(["CI", "IPCW", "AUC", "IAUC", "BS", "IBS"]))
print(metric.IPCW(tau=3))
print(metric.get_metrics_by_list_names(["NPLL", "NBLL", "INBLL"]))
