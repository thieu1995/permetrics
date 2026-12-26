"""See why joint scores depend on matching member IDs across locations."""

from permetrics import ForecastingMetric

# Read each member across both stations. Member 1 predicts (0, 0) in the first case and (0, 2) in the second.
# One time step, two stations and two members for each station.
observations = [[0, 0]]
together = [[[0, 2], [0, 2]]]
opposite = [[[0, 2], [2, 0]]]

# Both stations keep the same marginal values. CRPS stays fixed while joint scores detect the changed pairing.
for members in (together, opposite):
    metric = ForecastingMetric(observations, members)
    print("Marginal CRPS", metric.CRPS())
    print("Joint energy score", metric.ES())
    print("Variogram score", metric.VS())
