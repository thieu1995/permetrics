"""Choose a cutoff on a validation split and apply it to unseen observations."""

from permetrics import AnomalyDetectionMetric

# With this detector, smaller scores indicate more unusual observations.
validation = AnomalyDetectionMetric(
    y_true=[0, 0, 1, 0, 1, 0],
    y_pred=[0.6, 0.1, -0.5, 0.4, -0.3, 0.3],
    higher_is_anomaly=False,
)
threshold = validation.best_f1_threshold()
test = AnomalyDetectionMetric(
    y_true=[1, 0, 0, 1, 0],
    y_pred=[-0.7, 0.3, -0.4, -0.2, 0.1],
    threshold=threshold, higher_is_anomaly=False,
)
print("Validation cutoff", threshold)
print("Test confusion matrix", test.CM())
print(test.get_metrics_by_list_names(["PS", "RS", "F1S", "MCC", "AUC", "APS"]))
