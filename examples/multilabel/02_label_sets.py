"""Evaluate predicted tags with an explicit vocabulary, including empty sets."""

from permetrics import MultiLabelMetric

# Each set describes tags on one issue. The first issue lacks testing and the second has an extra docs tag.
actual = [{"python", "testing"}, {"python"}, set()]
predicted = [{"python"}, {"python", "docs"}, set()]
metric = MultiLabelMetric(
    actual, predicted, input_format="labels",
    labels=["python", "testing", "docs", "release"],
)

# Only the third issue matches exactly. zero_division=1 credits the empty/empty pair in sample Jaccard.
print(metric.get_metrics_by_dict({
    "AS": {},
    "HML": {},
    "F1S": {"average": "micro"},
    "JSI": {"average": "samples", "zero_division": 1},
}))
print("Precision by label", metric.PS(average=None))
print("Label confusion matrices", metric.CM())
print("Sample confusion matrices", metric.CM(samplewise=True))
