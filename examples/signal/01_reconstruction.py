"""Check amplitude errors and improvement over a noisy input."""

from permetrics import SignalMetric


reference = [1, -1, 0, 0]
noisy = [1, -1, 2, -2]
cleaned = [1, -1, 1, -1]
metric = SignalMetric(reference, cleaned, baseline=noisy)
print(metric.get_metrics_by_list_names(["MAE", "RMSE", "PRDN", "SNR", "SNRI", "SISDRI"]))
print(metric.get_metrics_by_dict({"PSNR": {"peak": 2}, "SSNR": {"frame_length": 2}}))
