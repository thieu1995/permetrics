"""Discrete divergence identities and reference CDF integrals."""

import numpy as np
import pytest
from scipy import stats
from scipy.spatial import distance

from permetrics import DistributionMetric


@pytest.mark.parametrize("base", [2, np.e, 10])
def test_information_and_vector_distances(base):
    rng = np.random.default_rng(108)
    p, q = rng.dirichlet(np.ones(9), size=2)
    metric = DistributionMetric(p, q, base=base)
    assert metric.KLD() == pytest.approx(stats.entropy(p, q, base=base))
    assert metric.RKLD() == pytest.approx(stats.entropy(q, p, base=base))
    assert metric.JD() == pytest.approx(metric.KLD() + metric.RKLD())
    assert metric.CE() == pytest.approx(stats.entropy(p, base=base) + metric.KLD())
    assert metric.CE(y_pred=p) == pytest.approx(stats.entropy(p, base=base))
    js = distance.jensenshannon(p, q, base=base)
    assert metric.JSD() == pytest.approx(js ** 2)
    assert metric.JSDIST() == pytest.approx(js)
    assert metric.JSD(base=2) == pytest.approx(distance.jensenshannon(p, q, base=2) ** 2)
    assert metric.TVD() == pytest.approx(1 - metric.HI())
    assert metric.HD() ** 2 == pytest.approx(1 - metric.BC())
    assert metric.BD() == pytest.approx(-np.log(metric.BC()))
    assert metric.CHI2() == pytest.approx(stats.chisquare(p, q).statistic)
    assert metric.TD() == pytest.approx(np.sum((p - q) ** 2 / (p + q)))
    assert metric.COS() == pytest.approx(1 - distance.cosine(p, q))
    for key, function in [("L1", distance.cityblock), ("L2", distance.euclidean), ("LINF", distance.chebyshev), ("CAN", distance.canberra)]:
        assert getattr(metric, key)() == pytest.approx(function(p, q))


def test_disjoint_support_and_shared_zero_bins():
    metric = DistributionMetric([2, 0, 0], [0, 0, 4], base=2)
    for name in ("KLD", "RKLD", "JD", "CHI2", "BD", "CE"):
        assert getattr(metric, name)() == np.inf
    assert metric.JSD() == metric.JSDIST() == metric.HD() == metric.TVD() == 1
    assert metric.HI() == metric.COS() == metric.BC() == 0
    assert metric.TD() == metric.CAN() == metric.L1() == 2
    assert metric.KS() == 1 and metric.WD() == 2
    assert metric.ED() == 2
    assert metric.KLD(y_pred=[1, 0, 0]) == 0


@pytest.mark.parametrize("support", [[-5, 1, 3], [4, -2, 7], [1.25, 1.5, 0.1]])
def test_ordered_distances(support):
    x, y = [2, 3, 5], [4, 2, 1]
    metric = DistributionMetric(x, y, support=support)
    assert metric.WD() == pytest.approx(stats.wasserstein_distance(support, support, x, y))
    assert metric.ED() == pytest.approx(stats.energy_distance(support, support, x, y))
    assert metric.KS() == pytest.approx(stats.ks_2samp(np.repeat(support, x), np.repeat(support, y)).statistic)


def test_distances_ignore_empty_remote_bins():
    p, q = [1, 2, 7, 0], [4, 4, 2, 0]
    for support in ([0, 1, 2, 10**16], [0, -1, -2, -(10**16)]):
        metric = DistributionMetric(p, q, support=support)
        # Absolute CDF gaps 0.3 and 0.5 on two unit intervals, then zero.
        assert metric.WD() == pytest.approx(0.8)
        assert metric.ED() == pytest.approx(np.sqrt(2 * (0.3**2 + 0.5**2)))

    # Keep an exact prefix agreement even when the remaining bins would cancel.
    far = 10**16
    equal = DistributionMetric([10, 0, 1, 3], [10, 1, 1, 2], support=[0, far, far + 1, far + 2])
    assert equal.WD() == pytest.approx(1 / 7)

    # A small nonzero tail is genuine. Do not clamp a small probability gap.
    tiny = DistributionMetric([1.0, 2.0**-50], [1.0, 0.0], support=[0, 2**50])
    assert tiny.WD() == pytest.approx(1.0)


def test_empirical_samples_and_units():
    u, v = [1, 1, 1, 4, 10], [3, 3, 4, 9]
    metric = DistributionMetric.from_samples(u, v)
    assert metric.KS() == pytest.approx(stats.ks_2samp(u, v).statistic)
    assert metric.WD() == pytest.approx(stats.wasserstein_distance(u, v))
    assert metric.ED() == pytest.approx(stats.energy_distance(u, v))
    assert DistributionMetric.from_samples([2 ** 60], [2 ** 60 + 1]).WD() == 1
    assert DistributionMetric.from_samples([2], [2, 2]).ED() == 0


def test_row_reductions_and_independent_normalization():
    metric = DistributionMetric([[2, 0], [0, 1]], [[0, 1], [0, 5]])
    np.testing.assert_array_equal(metric.TVD(), [1, 0])
    assert metric.TVD(multi_output="uniform_average") == 0.5
    assert metric.TVD(multi_output=[1, 3]) == 0.25
    assert metric.KLD(multi_output=[0, 1]) == 0
    assert DistributionMetric([1e308, 1e308], [1, 1]).TVD() == 0
    assert DistributionMetric([0, 1], [0, 1], normalize=False).KLD() == 0


@pytest.mark.parametrize("p, q", [([], []), ([0], [0]), ([-1], [1]), ([1], [1, 2]), ([[1]], [np.inf]), ([np.nan], [1]), ([1j], [1])])
def test_invalid_masses(p, q):
    with pytest.raises(ValueError):
        DistributionMetric(p, q).WD()


@pytest.mark.parametrize("kwargs", [
    {"base": 1}, {"base": np.inf}, {"multi_output": [1, 2]}, {"multi_output": [0]},
    {"multi_output": "unknown"}, {"normalize": False}, {"normalize": 1},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        DistributionMetric([1, 1], [1, 0], **kwargs).KLD()


@pytest.mark.parametrize("support", [[1, 1], [1], [np.nan, 3], [[1, 2]]])
def test_invalid_positions(support):
    with pytest.raises(ValueError):
        DistributionMetric([1, 2], [2, 1], support=support).WD()
