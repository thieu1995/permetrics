"""Check amplitude errors and improvement over a noisy input."""

from permetrics import SignalMetric

# These four samples represent a pulse followed by silence. The last two samples contain residual noise.
reference = [1, -1, 0, 0]
noisy = [1, -1, 2, -2]
cleaned = [1, -1, 1, -1]
metric = SignalMetric(reference, cleaned, baseline=noisy)

# Halving the residual amplitude reduces its power by four, so SNRI is about 6.02 dB.
# The PSNR peak of 2 sets the amplitude scale. Each SSNR frame contains two samples.
print(metric.get_metrics_by_list_names(["MAE", "RMSE", "PRDN", "SNR", "SNRI", "SISDRI"]))
print(metric.get_metrics_by_dict({"PSNR": {"peak": 2}, "SSNR": {"frame_length": 2}}))
