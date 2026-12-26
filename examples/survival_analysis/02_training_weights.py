"""Estimate censoring on independent training follow-up and vary the horizon."""

from permetrics import SurvivalAnalysisMetric

# A zero event flag indicates censoring. Training observations estimate the chance of remaining under follow-up.
metric = SurvivalAnalysisMetric(
    [2, 3, 5, 6], [0.9, 0.6, 0.7, 0.1], event_observed=[1, 0, 1, 1],
    train_time=[1, 2, 4, 5, 7], train_event=[1, 0, 1, 0, 1],
)

# AUC compares risks at each requested time. For BS replace risk scores with survival probabilities at time 4.
print("IPCW concordance up to time 6", metric.IPCW(tau=6))
print("AUC at times 2, 4 and 5", metric.AUC(times=[2, 4, 5]))
print("Brier score at time 4", metric.BS(y_pred=[0.1, 0.5, 0.6, 0.7], times=4))
