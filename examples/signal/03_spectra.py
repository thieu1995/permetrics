"""Compare short-time magnitudes and coherence of aligned sensor traces."""

import numpy as np

from permetrics import SignalMetric


time = np.arange(1024) / 256
reference = np.sin(2 * np.pi * 24 * time) + 0.1 * np.sin(2 * np.pi * 36 * time)
estimate = reference + np.random.default_rng(42).normal(scale=0.05, size=len(time))
metric = SignalMetric(reference, estimate, frame_length=128, hop_length=64, window="hamming")
print(metric.get_metrics_by_list_names(["SC", "LSD", "LMD", "MSC"]))
print("Distance with a higher magnitude floor", metric.LSD(floor=1e-4))
