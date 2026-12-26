"""Evaluate logged rewards, policy returns and reinforcement learning benchmarks."""

import numpy as np
from scipy.stats import trim_mean

from permetrics.evaluator import Evaluator
from permetrics.utils import reinforcement_util as ru
from permetrics.utils.data_util import check_number


class ReinforcementMetric(Evaluator):
    """Evaluate completed episodes or a table of benchmark scores.

    Args:
        rewards: One vector of step rewards or one such vector per episode.
            Episodes may have different lengths.
        gamma: Discount in [0, 1] for DR and off-policy return estimates.
        successes: Optional binary success flag per episode for SR.
        scores: Optional (runs, tasks) score matrix for aggregate metrics.
            Defaults to undiscounted episode returns for a single task.
        baseline: Scores from another policy on the same tasks for POI.
        lower: Shared or per-task lower reference score for NS.
        upper: Shared or per-task upper reference score for NS.
        behavior_probs: Probabilities assigned to the logged actions by the
            behavior policy, with one entry per step.
        target_probs: Corresponding probabilities under the evaluation policy.
    """

    SUPPORT = {
        "ER": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "DR": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "RPS": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "EL": {"type": "unknown", "range": "[1, +inf)", "best": "unknown"},
        "SR": {"type": "max", "range": "[0, 1]", "best": "1"},
        "MEDR": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "RSTD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "IQR": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "MAD": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "QR": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "CVAR": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "MEAN": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "MEDIAN": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "IQM": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "POI": {"type": "max", "range": "[0, 1]", "best": "1"},
        "PROFILE": {"type": "max", "range": "[0, 1]", "best": "1"},
        "NS": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "TIS": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "WIS": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "PDIS": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "WPDIS": {"type": "max", "range": "(-inf, +inf)", "best": "unknown"},
        "ESS": {"type": "unknown", "range": "[1, n]", "best": "unknown"},
    }

    def __init__(self, rewards=None, *, gamma=1.0, successes=None, scores=None, baseline=None, lower=None, upper=None,
                 behavior_probs=None, target_probs=None):
        super().__init__()
        self.rewards = rewards
        self.gamma = gamma
        self.successes = successes
        self.scores = scores
        self.baseline = baseline
        self.lower = lower
        self.upper = upper
        self.behavior_probs = behavior_probs
        self.target_probs = target_probs

    def get_processed_data(self, rewards=None):
        """Return the validated list of step reward vectors."""
        return ru.episodes(self.rewards if rewards is None else rewards, "rewards")

    def episode_returns(self, rewards=None, *, gamma=None):
        """Return a vector of discounted returns. Set gamma=1 for episode totals."""
        return ru.returns(self.get_processed_data(rewards), self.gamma if gamma is None else gamma)

    def episode_lengths(self, rewards=None):
        """Return the number of steps in each observed episode."""
        return np.array([len(row) for row in self.get_processed_data(rewards)])

    def _totals(self, rewards):
        return self.episode_returns(rewards, gamma=1)

    def _scores(self, scores):
        if scores is None:
            scores = self.scores if self.scores is not None else self._totals(None)
        return ru.score_matrix(scores, "scores")

    def _logs(self, behavior_probs, target_probs, rows=None):
        return ru.log_ratios(self.behavior_probs if behavior_probs is None else behavior_probs,
                             self.target_probs if target_probs is None else target_probs, rows)

    def _estimate(self, metric, rewards, behavior_probs, target_probs, gamma):
        rows = self.get_processed_data(rewards)
        logs = self._logs(behavior_probs, target_probs, rows)
        return ru.importance_estimate(metric, rows, logs, self.gamma if gamma is None else gamma)

    def mean_episode_return(self, rewards=None):
        """Mean undiscounted sum of rewards per episode."""
        return float(np.mean(self._totals(rewards)))

    def mean_discounted_return(self, rewards=None, *, gamma=None):
        """Mean return with a discount reset at the start of each episode."""
        return float(np.mean(self.episode_returns(rewards, gamma=gamma)))

    def reward_per_step(self, rewards=None):
        """Total reward divided by the number of observed steps."""
        rows = self.get_processed_data(rewards)
        return float(sum(row.sum() for row in rows) / sum(map(len, rows)))

    def mean_episode_length(self, rewards=None):
        """Average number of observed steps per episode."""
        return float(np.mean(self.episode_lengths(rewards)))

    def success_rate(self, rewards=None, *, successes=None, threshold=None):
        """Fraction of episodes with an explicit success flag or a return reaching a threshold."""
        if threshold is not None:
            if successes is not None:
                raise ValueError("Choose either explicit successes or a return threshold.")
            return float(np.mean(self._totals(rewards) >= check_number(threshold, "threshold")))
        flags = np.asarray(self.successes if successes is None else successes)
        if flags.ndim != 1 or not flags.size or flags.dtype.kind not in "biuf" or not np.isin(flags, [0, 1]).all():
            raise ValueError("Supply binary successes or a return threshold.")
        if (rewards is not None or self.rewards is not None) and len(flags) != len(self.get_processed_data(rewards)):
            raise ValueError("Supply one success indicator per episode.")
        return float(np.mean(flags))

    def median_return(self, rewards=None):
        """Median undiscounted episode return."""
        return float(np.median(self._totals(rewards)))

    def return_standard_deviation(self, rewards=None, *, ddof=0):
        """Standard deviation of episode returns using the population convention by default."""
        totals = self._totals(rewards)
        if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)) or not 0 <= ddof < len(totals):
            raise ValueError("ddof must be a nonnegative integer smaller than the episode count.")
        return float(np.std(totals, ddof=ddof))

    def return_interquartile_range(self, rewards=None):
        """Interquartile range of undiscounted episode returns."""
        low, high = np.quantile(self._totals(rewards), [0.25, 0.75])
        return float(high - low)

    def return_median_absolute_deviation(self, rewards=None):
        """Median absolute deviation of episode returns without a normality correction."""
        totals = self._totals(rewards)
        return float(np.median(np.abs(totals - np.median(totals))))

    def return_quantile(self, rewards=None, *, q=0.5):
        """Linearly interpolated empirical quantile of episode returns."""
        return float(np.quantile(self._totals(rewards), ru.unit_interval(q, "q")))

    def conditional_value_at_risk(self, rewards=None, *, alpha=0.1):
        """Mean of the lowest alpha fraction of returns, including fractional boundary mass."""
        return ru.lower_tail(self._totals(rewards), alpha)

    def aggregate_mean(self, scores=None):
        """Mean over tasks of their mean run scores."""
        return float(self._scores(scores).mean())

    def aggregate_median(self, scores=None):
        """Median of per-task mean scores across runs."""
        return float(np.median(self._scores(scores).mean(axis=0)))

    def interquartile_mean(self, scores=None):
        """Mean of pooled scores after trimming a quarter of the observations from each end."""
        return float(trim_mean(self._scores(scores), proportiontocut=0.25, axis=None))

    def probability_of_improvement(self, scores=None, *, baseline=None):
        """Average probability that a random run beats a baseline run on the same task, splitting ties."""
        return ru.improvement_probability(self._scores(scores), self.baseline if baseline is None else baseline)

    def performance_profile(self, scores=None, *, thresholds=1.0):
        """Fraction of run-task scores strictly exceeding one or more thresholds."""
        limits = np.asarray(thresholds)
        if limits.ndim > 1 or not limits.size or limits.dtype.kind not in "iuf" or not np.isfinite(limits).all():
            raise ValueError("thresholds must be a finite scalar or vector.")
        values = np.sort(self._scores(scores), axis=None)
        fractions = (values.size - np.searchsorted(values, limits, side="right")) / values.size
        return float(fractions) if limits.ndim == 0 else fractions

    def normalized_score(self, scores=None, *, lower=None, upper=None):
        """Mean score relative to lower and upper task anchors, without clipping."""
        values = self._scores(scores)
        low = ru.anchor(self.lower if lower is None else lower, values.shape[1], "lower")
        high = ru.anchor(self.upper if upper is None else upper, values.shape[1], "upper")
        if np.any(high <= low):
            raise ValueError("Every upper score must exceed its corresponding lower score.")
        return float(np.mean((values - low) / (high - low)))

    def trajectory_importance_sampling(self, rewards=None, *, behavior_probs=None, target_probs=None, gamma=None):
        """Ordinary trajectory-wise importance sampling estimate of the target policy return."""
        return self._estimate("TIS", rewards, behavior_probs, target_probs, gamma)

    def weighted_importance_sampling(self, rewards=None, *, behavior_probs=None, target_probs=None, gamma=None):
        """Self-normalized estimate using final trajectory weights."""
        return self._estimate("WIS", rewards, behavior_probs, target_probs, gamma)

    def per_decision_importance_sampling(self, rewards=None, *, behavior_probs=None, target_probs=None, gamma=None):
        """Per-decision estimate using action probability ratios up to each reward."""
        return self._estimate("PDIS", rewards, behavior_probs, target_probs, gamma)

    def weighted_per_decision_importance_sampling(self, rewards=None, *, behavior_probs=None, target_probs=None, gamma=None):
        """Self-normalized per-decision estimate using a separate denominator at each step."""
        return self._estimate("WPDIS", rewards, behavior_probs, target_probs, gamma)

    def effective_sample_size(self, behavior_probs=None, target_probs=None):
        """Effective number of trajectories from the concentration of their importance weights."""
        logs = self._logs(behavior_probs, target_probs)
        weights = ru.normalized_weights(np.array([row[-1] for row in logs]))
        return float(1 / np.dot(weights, weights))

    ER = MER = average_return = mean_return = mean_episode_return
    DR = discounted_return = mean_discounted_return
    RPS = average_reward_per_step = reward_per_step
    EL = MEL = average_episode_length = mean_episode_length
    SR = success_rate
    MEDR = median_return
    RSTD = STD = return_standard_deviation
    IQR = return_interquartile_range
    MAD = return_median_absolute_deviation
    QR = return_quantile
    CVAR = CVaR = conditional_value_at_risk
    MEAN = aggregate_mean
    MEDIAN = aggregate_median
    IQM = aggregate_iqm = interquartile_mean
    POI = probability_of_superiority = probability_of_improvement
    PROFILE = performance_profile
    NS = normalized_score
    TIS = IS = ordinary_importance_sampling = trajectory_importance_sampling
    WIS = SNTIS = self_normalized_importance_sampling = weighted_importance_sampling
    PDIS = per_decision_importance_sampling
    WPDIS = SNPDIS = self_normalized_per_decision_importance_sampling = weighted_per_decision_importance_sampling
    ESS = effective_sample_size
