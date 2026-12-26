"""Measure reward, success and downside risk on unequal-length rollouts."""

from permetrics import ReinforcementMetric

# Each inner list holds step rewards from one completed episode. A success flag records whether its goal was met.
rewards = [[1, 2], [4], [-1, 1], [1, 2, 3]]
metric = ReinforcementMetric(rewards, gamma=0.5, successes=[1, 1, 0, 1])

# At gamma=0.5 the first discounted return is 1 + 0.5 * 2 = 2. A later reward counts less.
# Three episodes succeeded by flag. Only two have an undiscounted return of at least four.
print("Episode lengths", metric.episode_lengths())
print("Discounted returns", metric.episode_returns())
print(metric.get_metrics_by_list_names(["ER", "DR", "EL", "RPS", "SR", "IQR", "MAD"]))
print(metric.get_metrics_by_dict({"QR": {"q": 0.25}, "CVAR": {"alpha": 0.375}}))
print("Fraction with at least four reward units", metric.SR(threshold=4))
