"""Find a delayed pulse independently in each channel."""

import numpy as np

from permetrics import SignalMetric

# Rows are time samples and columns are channels. At 1,000 Hz, a sample is one millisecond.
reference = np.zeros((64, 2))
reference[12, :] = 1
estimate = np.zeros_like(reference)
estimate[14, 0] = 0.8
estimate[11, 1] = -1
metric = SignalMetric(reference, estimate, sample_rate=1000)

# The first pulse is 2 ms late. The inverted pulse is 1 ms early, which gives a negative lag.
# Absolute peak correlation can remain high despite the polarity reversal.
print("Delay in milliseconds", 1000 * metric.LAG(max_lag=5))
print("Absolute peak correlation", metric.PNCC())
print("Weighted waveform error", metric.RMSE(multi_output=[1, 2]))
