"""Score decisions across a large vocabulary without expanding the indicators."""

from scipy.sparse import csr_matrix
from permetrics import MultiLabelMetric


shape = (3, 100_000)
actual = csr_matrix(([1, 1, 1], ([0, 0, 1], [3, 17, 90001])), shape=shape)
predicted = csr_matrix(([1, 1], ([0, 1], [3, 90001])), shape=shape)
metric = MultiLabelMetric(actual, predicted)
print("Exact match", metric.AS())
print("Hamming loss", metric.HML())
print("Micro F1", metric.F1S(average="micro"))
print("Example F1", metric.F1S(average="samples", zero_division=1))
