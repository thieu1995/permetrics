"""Compare short-time magnitudes and coherence of aligned sensor traces."""

import numpy as np

from permetrics import SignalMetric

# Four seconds at 256 samples per second contain 24 Hz and 36 Hz components plus seeded sensor noise.
time = np.arange(1024) / 256
reference = np.sin(2 * np.pi * 24 * time) + 0.1 * np.sin(2 * np.pi * 36 * time)
estimate = reference + np.random.default_rng(42).normal(scale=0.05, size=len(time))
metric = SignalMetric(reference, estimate, frame_length=128, hop_length=64, window="hamming")

# A 128-sample frame spans half a second. A 64-sample hop overlaps consecutive frames by 50%.
# Smaller spectral distances and coherence closer to 1 indicate better agreement.
print(metric.get_metrics_by_list_names(["SC", "LSD", "LMD", "MSC"]))
print("Distance with a higher magnitude floor", metric.LSD(floor=1e-4))
