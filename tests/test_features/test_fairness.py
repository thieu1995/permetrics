"""Differences and ratios across groups, including missing denominators."""

import numpy as np
import pytest

from permetrics import FairnessMetric


TRUE = [1, 1, 0, 0, 1, 1, 0, 0]
PRED = [1, 0, 1, 0, 1, 1, 1, 0]
GROUP = ["a"] * 4 + ["b"] * 4


def test_between_groups():
    metric = FairnessMetric(TRUE, PRED, GROUP)
    assert metric.group_metrics()["a"] == dict(weight=4, SR=0.5, TPR=0.5, FPR=0.5, PPV=0.5, NPV=0.5, ACC=0.5, ERR=0.5)
    assert metric.DPD() == metric.ACCD() == metric.ERRD() == metric.AAOD() == 0.25
    assert metric.DPR() == metric.ACCR() == 2 / 3
    assert metric.EOD() == metric.EOR() == metric.NPVD() == metric.NPVR() == metric.ERRR() == 0.5
    assert metric.EODDS() == metric.EORATIO() == 0.5
    assert metric.FPRD() == 0
    assert metric.FPRR() == 1
    assert metric.PPD() == pytest.approx(1 / 6)
    assert metric.PPR() == 0.75
    assert metric.TI(y_pred=TRUE) == 0
    assert metric.TI([1, 0], [0, 1]) == pytest.approx(np.log(2))


def test_intersections_threshold_weights_and_no_truth():
    groups = [["a", 0], ["a", 0], ["a", 1], ["b", 1]]
    m = FairnessMetric(y_pred=[0.6, 0.1, 0.6, 0.4], sensitive_features=groups, sample_weight=[2, 1, 1, 1])
    assert m.group_metrics()[("a", 0)] == {"weight": 3, "SR": 2 / 3}
    assert m.DPD() == 1
    assert m.DPR(threshold=0.4) == 2 / 3
    assert m.DPR(threshold=0.8) == 1
    with pytest.raises(ValueError):
        m.EOD()
    with pytest.raises(ValueError):
        m.TI()


def test_undefined_rates_are_visible():
    m = FairnessMetric([1, 1, 0], [1, 0, 1], ["a", "a", "b"])
    assert np.isnan(m.EODDS())
    assert np.isnan(m.FPRR())
    assert np.isnan(m.NPVD())
    assert FairnessMetric([1, 0], [1, 0], [0, 1], zero_division=0).EOD() == 1


@pytest.mark.parametrize("kwargs", [
    {"y_true": [1, -1]}, {"y_pred": [np.nan, 0]}, {"threshold": 2}, {"sensitive_features": [1]},
    {"sensitive_features": [1, 1]}, {"sensitive_features": [1, None]}, {"sample_weight": [-1, 0]},
    {"sample_weight": [1, 0]}, {"zero_division": 2},
])
def test_invalid_data(kwargs):
    with pytest.raises(ValueError):
        FairnessMetric(**{**dict(y_true=[0, 1], y_pred=[1, 0], sensitive_features=[1, 2]), **kwargs}).DPD()


def test_zero_benefit():
    with pytest.raises(ValueError):
        FairnessMetric([1, 1], [0, 0]).TI()
