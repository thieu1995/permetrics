"""Reference tables, transactions and degenerate association rules."""

import numpy as np
import pytest
from scipy.stats import chi2_contingency

from permetrics import AssociationRuleMetric


EXPECTED = {
    "SUP": 0.3, "COV": 0.4, "CS": 0.5, "CONF": 0.75, "RC": 0.6, "LIFT": 1.5, "LEV": 0.1,
    "CONV": 2, "AV": 0.25, "CF": 0.5, "ZHANG": 5 / 9, "COS": 3 / np.sqrt(20), "JAC": 0.5,
    "KULC": 0.675, "ALLCONF": 0.6, "MAXCONF": 0.75, "IR": 1 / 6, "OR": 6, "YQ": 5 / 7,
    "PHI": 1 / np.sqrt(6), "CHI2": 5 / 3,
}


@pytest.mark.parametrize("name, expected", EXPECTED.items())
def test_representations(name, expected):
    counts = AssociationRuleMetric.from_counts(3, 1, 2, 4)
    baskets = [["milk", "bread", "tea"]] * 3 + [["milk", "tea"]] + [["bread"]] * 2 + [[], ["milk"], ["tea"], ["juice"]]
    data = AssociationRuleMetric.from_transactions(iter(baskets), {"milk", "tea"}, {"bread"})
    assert getattr(counts, name)() == pytest.approx(expected)
    assert getattr(data, name)() == pytest.approx(expected)
    np.testing.assert_array_equal(data.contingency_table(), [[3, 1], [2, 4]])


def test_reversal_and_frequency_weights():
    metric = AssociationRuleMetric([1, 1, 0, 0], [1, 0, 1, 0], sample_weight=[4, 3, 8, 2])
    assert metric.CONF(metric.y_pred, metric.y_true) == metric.RC()
    assert metric.CHI2() == pytest.approx(chi2_contingency(metric.contingency_table(), correction=False).statistic)
    assert metric.LIFT(sample_weight=[1] * 4) == 1
    assert metric.PHI() < 0 and metric.LEV() < 0


def test_undefined_and_perfect_rules():
    empty = AssociationRuleMetric.from_counts(0, 0, 0, 4, zero_division=-1)
    assert empty.RC() == empty.OR() == empty.CONF() == empty.KULC() == empty.CHI2() == -1
    exact = AssociationRuleMetric.from_counts(2, 0, 1, 7)
    assert np.isinf(exact.OR()) and np.isinf(exact.CONV())
    assert exact.CF() == pytest.approx(1)
    opposite = AssociationRuleMetric.from_counts(0, 3, 2, 0)
    assert opposite.ZHANG() == pytest.approx(-1)
    assert opposite.PHI() == pytest.approx(-1)


@pytest.mark.parametrize("weight", [[1, -1], [1], [0, 0], [np.nan, 0]])
def test_bad_frequencies(weight):
    with pytest.raises(ValueError):
        AssociationRuleMetric([1, 0], [1, 1], sample_weight=weight).SUP()


@pytest.mark.parametrize("left, right", [([], ["y"]), (["x"], ["x"]), ("x", ["y"])])
def test_bad_rule(left, right):
    with pytest.raises(ValueError):
        AssociationRuleMetric.from_transactions([["x", "y"]], left, right)


def test_bad_baskets_and_vectors():
    with pytest.raises(ValueError):
        AssociationRuleMetric.from_transactions(["xy"], ["x"], ["y"])
    with pytest.raises(ValueError):
        AssociationRuleMetric([1], []).CONF()
    with pytest.raises(ValueError):
        AssociationRuleMetric([1], [2]).RC()
    with pytest.raises(ValueError):
        AssociationRuleMetric(zero_division=np.nan)
