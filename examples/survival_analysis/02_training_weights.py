"""Estimate censoring on independent training follow-up and vary the horizon."""

from permetrics import SurvivalAnalysisMetric


metric = SurvivalAnalysisMetric(
    [2, 3, 5, 6], [0.9, 0.6, 0.7, 0.1], event_observed=[1, 0, 1, 1],
    train_time=[1, 2, 4, 5, 7], train_event=[1, 0, 1, 0, 1],
)
print(metric.IPCW(tau=6))
print(metric.AUC(times=[2, 4, 5]))
print(metric.BS(y_pred=[0.1, 0.5, 0.6, 0.7], times=4))
