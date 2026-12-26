"""Distinguish a late alarm from an early one and a fragmented response."""

from permetrics import AnomalyDetectionMetric

# Each 1 means the system was down for one minute. A consecutive run of ones counts as one incident.
truth = [0, 1, 1, 1, 1, 1, 0, 1, 0]
early = [0, 1, 1, 0, 0, 0, 0, 1, 0]
late = [0, 0, 0, 0, 1, 1, 0, 1, 0]
split = [0, 1, 0, 1, 0, 0, 0, 1, 0]

# The late response takes three minutes to catch the first incident and zero for the next. MTTD is 1.5.
# MTTD measures the delay to first detection in samples. RR with front bias rewards earlier hits.
for name, alerts in [("early", early), ("late", late), ("split", split)]:
    metric = AnomalyDetectionMetric(truth, alerts)
    print(name, metric.get_metrics_by_list_names(["F1S", "EF1", "CF1", "MTTD"]))
    print("Recall favoring early detection", metric.RR(bias="front"))
    print("Range F1 with a fragmentation penalty", metric.RF1())
    print("Range F1 without that penalty", metric.RF1(cardinality="one"))
