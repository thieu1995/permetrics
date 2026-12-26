"""Right censoring, weighted risk pairs, survival curves and invalid horizons."""

import numpy as np
import pytest

from permetrics import SurvivalAnalysisMetric


def test_censored_ties_and_truncation():
    metric = SurvivalAnalysisMetric([1, 2, 2, 3], [3, 1, 1, 2], [1, 0, 1, 1])
    assert metric.CI() == 3.5 / 5
    assert metric.DXY() == pytest.approx(0.4)
    # The event leaves three subjects at risk at t=2. Remove it before the censoring jump to G=1/2.
    assert metric.IPCW() == pytest.approx((3 + 0.5 * 4) / (3 + 2 * 4))
    assert metric.IPCW(tau=2) == 1
    assert metric.CI(y_pred=[0, 0, 0, 0]) == 0.5
    assert metric.CI(y_pred=[0, 1, 1, 2], tied_tol=5) == 0.5
    assert SurvivalAnalysisMetric([2, 2, 3], [2, 3, 1]).CI() == 1


def test_breslow_likelihood_and_large_log_risks():
    metric = SurvivalAnalysisMetric([2, 1, 2], [0, 0, 0])
    assert metric.NPLL() == pytest.approx((np.log(3) + 2 * np.log(2)) / 3)
    assert metric.NPLL(y_pred=[1000] * 3) == pytest.approx(metric.NPLL())
    assert metric.NPLL(event_observed=[0, 1, 0]) == pytest.approx(np.log(3))


def test_weighted_losses_and_dynamic_rankings():
    m = SurvivalAnalysisMetric([1, 2, 3, 4], [4, 1, 2, 3], [1, 0, 1, 1], times=[1, 3],
                               survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]])
    expected = [0.4 ** 2 / 4, (0.01 + 1.5 * (0.25 + 0.04)) / 4]
    np.testing.assert_allclose(m.BS(), expected)
    assert m.IBS() == pytest.approx(np.mean(expected))
    assert m.NBLL()[0] == pytest.approx(-np.log(0.6) / 4)
    assert m.INBLL() == pytest.approx(np.mean(m.NBLL()))
    np.testing.assert_allclose(m.AUC(), [1, 1 / 2.5])
    assert m.IAUC() == pytest.approx((0.25 + 0.375 / 2.5) / 0.625)
    assert m.AUC(times=3) == pytest.approx(0.4)
    np.testing.assert_allclose(m.AUC(y_pred=np.ones((4, 2))), [0.5, 0.5])


def test_independent_training_and_single_horizon():
    m = SurvivalAnalysisMetric([1, 3], [0, 1], times=2, train_time=[1, 2, 4], train_event=[1, 0, 1])
    assert m.BS() == m.NBLL() == 0
    assert m.BS(y_pred=[1, 0]) == 1.5
    assert np.isfinite(m.NBLL(y_pred=[1, 0]))
    assert m.IPCW() == 0


@pytest.mark.parametrize("method, params", [
    ("CI", {"y_true": []}), ("CI", {"y_true": [-1, 2]}), ("CI", {"event_observed": [0, 0]}),
    ("CI", {"y_pred": [1]}), ("CI", {"tied_tol": -1}), ("NPLL", {"event_observed": [0, 0]}),
    ("AUC", {"times": [2, 1]}), ("AUC", {"times": 0}), ("AUC", {"times": 3}), ("AUC", {"tied_tol": -1}),
    ("AUC", {"y_pred": [[1, 2]]}), ("BS", {"y_pred": [1.01, 0]}), ("BS", {"times": [1, 2], "y_pred": [[0, 1], [1, 1]]}),
    ("IBS", {}), ("IPCW", {"tau": -1}), ("IPCW", {"tau": 0.5})
])
def test_invalid_inputs(method, params):
    with pytest.raises(ValueError):
        getattr(SurvivalAnalysisMetric([1, 3], [1, 0], times=2), method)(**params)


def test_censoring_support():
    with pytest.raises(ValueError):
        SurvivalAnalysisMetric([1, 2], [1, 0], train_time=[1, 2]).IPCW()
    with pytest.raises(ValueError):
        SurvivalAnalysisMetric([1, 2], [1, 0], [1, 0], times=2).BS()
