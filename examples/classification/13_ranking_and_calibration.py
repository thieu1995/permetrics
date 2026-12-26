"""Compare hard predictions, rankings and probability calibration."""

from permetrics import ClassificationMetric


print(ClassificationMetric([0, 0, 0, 1], [0, 0, 0, 0]).BAS())

# The score columns follow this explicit order, including an unobserved label.
labels = ["dog", "cat", "fish"]
metric = ClassificationMetric(
    y_true=["dog", "dog", "cat"],
    y_pred=[[0.6, 0.2, 0.2], [0.3, 0.1, 0.6], [0.2, 0.7, 0.1]],
)
print(metric.top_k_accuracy_score(k=2, labels=labels))
print(metric.APS(average=None, labels=labels))
print(metric.get_metrics_by_dict({
    "ECE": {"labels": labels, "n_bins": 10},
    "MCE": {"labels": labels, "n_bins": 10},
}))

# For binary classification, pass a vector of positive-class scores.
print(ClassificationMetric(["no", "yes", "yes"], [0.2, 0.5, 0.8]).APS(pos_label="yes"))
