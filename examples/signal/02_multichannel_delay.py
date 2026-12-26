"""Find a delayed pulse independently in each channel."""

import numpy as np

from permetrics import SignalMetric


reference = np.zeros((64, 2))
reference[12, :] = 1
estimate = np.zeros_like(reference)
estimate[14, 0] = 0.8
estimate[11, 1] = -1
metric = SignalMetric(reference, estimate, sample_rate=1000)
print("Delay in milliseconds", 1000 * metric.LAG(max_lag=5))
print("Absolute peak correlation", metric.PNCC())
print("Weighted waveform error", metric.RMSE(multi_output=[1, 2]))
