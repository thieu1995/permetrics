"""Episode-level, benchmark and logged-policy evaluation contracts."""

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from permetrics import ReinforcementMetric


REWARDS = [[1, 2], [4], [-1, 1], [1, 2, 3]]


def test_episode_statistics_and_discount_reset():
    metric = ReinforcementMetric(REWARDS, gamma=0.5, successes=[True, True, False, True])
    np.testing.assert_array_equal(metric.episode_returns(), [2, 4, -0.5, 2.75])
    np.testing.assert_array_equal(metric.episode_returns(gamma=1), [3, 4, 0, 6])
    np.testing.assert_array_equal(metric.episode_lengths(), [2, 1, 2, 3])
    assert metric.ER() == metric.DR(gamma=1) == 3.25
    assert metric.DR() == 2.0625
    assert metric.DR(gamma=0) == 1.25
    assert metric.RPS() == 13 / 8
    assert metric.EL() == 2
    assert metric.SR() == 0.75
    assert metric.SR(threshold=4) == 0.5
    assert ReinforcementMetric(successes=[1, 0, 1]).SR() == pytest.approx(2 / 3)
    assert metric.DR([1, 2, 3]) == 2.75
    assert metric.ER(np.array([[1, 2], [3, 4]])) == 5


def test_return_dispersion_and_fractional_lower_tail():
    metric = ReinforcementMetric(REWARDS)
    assert metric.MEDR() == metric.QR() == 3.5
    assert metric.RSTD() == pytest.approx(np.sqrt(4.6875))
    assert metric.RSTD(ddof=1) == 2.5
    assert metric.MAD() == 1.5
    assert metric.IQR() == 2.25
    assert metric.QR(q=0.25) == 2.25
    assert metric.CVAR() == 0
    assert metric.CVAR(alpha=0.375) == 1
    assert metric.CVAR(alpha=1) == metric.ER()
    assert metric.CVAR([[-5], [-2], [-2], [10]], alpha=0.5) == -3.5


def test_benchmark_axis_trimming_and_profile():
    scores = [[1, 2, 7], [1, 5, 100]]
    m = ReinforcementMetric(scores=scores, lower=[0, 1, 5], upper=[1, 3, 10])
    assert m.MEAN() == 116 / 6
    assert m.MEDIAN() == 3.5
    assert m.IQM() == 15 / 4
    assert m.NS() == pytest.approx((1 + 0.5 + 0.4 + 1 + 2 + 19) / 6)
    assert m.NS(scores=[-1, 3], lower=0, upper=1) == 1
    assert m.PROFILE() == 4 / 6
    np.testing.assert_allclose(m.PROFILE(thresholds=[7, 0, 1, 100]), [1 / 6, 1, 4 / 6, 0])
    assert ReinforcementMetric(REWARDS).IQM() == 3.5


def test_improvement_distinguishes_large_integer_scores():
    scores = np.array([2**60 + 1, 2**60 + 2], dtype=np.uint64)
    baseline = np.array([2**60, 2**60 + 1], dtype=np.int64)
    # Three wins and one tie in the four comparisons.
    metric = ReinforcementMetric(scores=scores, baseline=baseline)
    assert metric.POI() == 0.875
    assert metric.POI(baseline, baseline=scores) == 0.125

    # A negative score cannot beat an unsigned reading. Keep all four pairs.
    signed = np.array([-1, 2**60 + 1], dtype=np.int64)
    unsigned = np.array([2**60, 2**63], dtype=np.uint64)
    assert metric.POI(signed, baseline=unsigned) == 0.25
    assert metric.POI(unsigned, baseline=signed) == 0.75


def test_improvement_on_each_task_across_different_run_counts():
    rng = np.random.default_rng(42)
    a, b = rng.integers(0, 6, (7, 4)), rng.integers(0, 6, (11, 4))
    m = ReinforcementMetric(scores=a, baseline=b)
    expected = [mannwhitneyu(x, y, alternative="greater").statistic / (7 * 11) for x, y in zip(a.T, b.T)]
    assert m.POI() == pytest.approx(np.mean(expected))
    assert m.POI(baseline=a) == 0.5
    assert m.POI([1, 2], baseline=[0, 1]) == 0.875
    assert m.POI(b, baseline=a) == pytest.approx(1 - m.POI())


def test_trajectory_and_prefix_weights():
    # Prefix weights [2, 1] and [0.5, 0.5]. Discounted episode returns are 2 and 5.
    m = ReinforcementMetric([[1, 2], [3, 4]], gamma=0.5, behavior_probs=[[0.5, 1], [1, 1]], target_probs=[[1, 0.5], [0.5, 1]])
    assert m.TIS() == pytest.approx((2 + 2.5) / 2)
    assert m.WIS() == pytest.approx((2 + 2.5) / 1.5)
    assert m.PDIS() == pytest.approx((2 + 1 + 1.5 + 1) / 2)
    assert m.WPDIS() == pytest.approx(3.5 / 2.5 + 2 / 1.5)
    assert m.ESS() == pytest.approx(2.25 / 1.25)
    assert m.PDIS(gamma=0) == pytest.approx(1.75)
    assert m.WPDIS(gamma=0) == pytest.approx(1.4)


@pytest.mark.parametrize("gamma", [0.0, 0.6, 1.0])
def test_ragged_episodes_against_absorbing_state_padding(gamma):
    rng = np.random.default_rng(82)
    lengths = [1, 4, 2, 1, 6, 7]
    rewards = [rng.normal(size=n) for n in lengths]
    behavior = [rng.uniform(0.1, 1, n) for n in lengths]
    target = [rng.uniform(0, 1, n) for n in lengths]
    m = ReinforcementMetric(rewards, gamma=gamma, behavior_probs=behavior, target_probs=target)

    def padded(rows, fill):
        return np.array([np.pad(row, (0, max(lengths) - len(row)), constant_values=fill) for row in rows])

    discounted = padded(rewards, 0) * gamma ** np.arange(max(lengths))
    w = np.cumprod(padded(target, 1) / padded(behavior, 1), axis=1)
    assert m.TIS() == pytest.approx(np.mean(discounted.sum(axis=1) * w[:, -1]))
    assert m.WIS() == pytest.approx(np.average(discounted.sum(axis=1), weights=w[:, -1]))
    assert m.PDIS() == pytest.approx((discounted * w).sum() / len(lengths))
    assert m.WPDIS() == pytest.approx(np.sum(discounted * w / w.sum(axis=0)))
    for method in (m.TIS, m.WIS, m.PDIS, m.WPDIS):
        assert method(target_probs=behavior) == pytest.approx(m.DR())


def test_log_space_normalization_and_large_weights():
    rewards = np.ones((2, 1200))
    m = ReinforcementMetric(rewards, behavior_probs=rewards * 0.25, target_probs=rewards)
    assert m.ESS() == pytest.approx(2)
    assert m.WIS() == pytest.approx(1200)
    assert m.WPDIS() == pytest.approx(1200)
    assert m.WIS(behavior_probs=rewards, target_probs=rewards * 0.25) == pytest.approx(1200)
    with pytest.raises(ValueError, match="floating-point range"):
        m.TIS()


def test_zero_target_probability():
    m = ReinforcementMetric([2, 4], behavior_probs=[1, 1], target_probs=[1, 0])
    assert m.TIS() == 0
    assert m.PDIS() == 2
    assert m.WPDIS(gamma=0) == 2
    for method in (m.WIS, m.WPDIS, m.ESS):
        with pytest.raises(ValueError, match="positive total"):
            method()
    assert m.TIS(rewards=[0, 0], target_probs=[1, 1]) == 0


@pytest.mark.parametrize("name, kwargs", [
    ("ER", {"rewards": []}), ("ER", {"rewards": [[], [0]]}), ("ER", {"rewards": 0}), ("ER", {"rewards": [np.nan]}),
    ("DR", {"gamma": -1}), ("DR", {"gamma": np.inf}), ("DR", {"gamma": True}),
    ("SR", {}), ("SR", {"successes": [1]}), ("SR", {"successes": [1, 2]}), ("SR", {"successes": [1], "threshold": 0}),
    ("RSTD", {"ddof": 4}), ("QR", {"q": 1.1}), ("CVAR", {"alpha": 0}), ("MEAN", {"scores": [[]]}),
    ("PROFILE", {"thresholds": [0, np.nan]}), ("POI", {"baseline": [[0, 1]]}), ("NS", {}),
    ("NS", {"lower": 1, "upper": 0}), ("ESS", {"behavior_probs": [1], "target_probs": [-1]}),
    ("ESS", {"behavior_probs": [0], "target_probs": [1]}), ("TIS", {"behavior_probs": [1], "target_probs": [1]}),
    ("WIS", {"behavior_probs": [1, 1], "target_probs": [1]}),
])
def test_invalid_inputs(name, kwargs):
    with pytest.raises(ValueError):
        getattr(ReinforcementMetric(REWARDS), name)(**kwargs)
