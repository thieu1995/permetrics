"""Hand-computed examples and multi-label input, tie and aggregation contracts."""

import numpy as np
import pytest
from scipy import sparse

from permetrics import Evaluator, MultiLabelMetric
from permetrics.utils import multilabel_util


Y = [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
S = [[0.8, 0.3, 0.6], [0.2, 0.7, 0.1], [0.1, 0.2, 0.6]]
# Only the first sample is wrong at 0.5. Its second positive is ranked third.
EXPECTED = {
    "AS": 2 / 3, "ZOL": 1 / 3, "HML": 2 / 9, "HAS": 7 / 9,
    "PS": 5 / 6, "RS": 5 / 6, "F1S": 7 / 9, "F2S": (1 + 5 / 9 + 5 / 6) / 3, "FBS": 7 / 9,
    "JSI": 2 / 3, "SS": 5 / 6, "NPV": 5 / 6, "BAS": 5 / 6,
    "GMS": (1 + np.sqrt(2)) / 3, "MCC": 2 / 3, "CKS": 0.6,
    "LRAP": 17 / 18, "LRL": 1 / 6, "CE": 5 / 3, "OE": 0,
    "P": 1, "R": 5 / 6, "NDCG": 1, "APS": 5 / 6, "AUC": 11 / 12,
    "BCE": -np.log(0.8 * 0.3 * 0.4 * 0.8 * 0.7 * 0.9 * 0.9 * 0.8 * 0.6) / 9,
    "BSL": 1.24 / 9,
}


@pytest.mark.parametrize("name, expected", EXPECTED.items())
def test_short_and_full_names(name, expected):
    evaluator = MultiLabelMetric(Y, S)
    assert isinstance(evaluator, Evaluator)
    method = getattr(evaluator, name)
    assert isinstance(method(), float)
    assert method() == pytest.approx(expected)
    assert getattr(MultiLabelMetric(), method.__name__)(Y, S) == pytest.approx(expected)
    assert evaluator.get_metric_by_name(name) == {name: pytest.approx(expected)}
    direction = "min" if name in {"ZOL", "HML", "LRL", "CE", "OE", "BCE", "BSL"} else "max"
    assert evaluator.get_support(name, verbose=False)["type"] == direction


def test_support_and_dispatch(capsys):
    metric = MultiLabelMetric(Y, S)
    assert metric.get_support("all").keys() == EXPECTED.keys()
    assert "LRAP" in capsys.readouterr().out
    assert metric.get_support("F1S")["best"] == "1"
    with pytest.raises(ValueError, match="support"):
        metric.get_support("unsupported")
    assert metric.get_metrics_by_list_names(list(EXPECTED)) == pytest.approx(EXPECTED)
    assert metric.get_metrics_by_dict({"F1S": {"average": "micro"}, "P": {"k": 3}}) == pytest.approx({"F1S": 0.75, "P": 4 / 9})
    result = metric.get_metrics_by_list_names(["PS", "R"], [{"average": "samples"}, {"k": 3}])
    assert result == pytest.approx({"PS": 5 / 6, "R": 1})


def test_score_metrics_cannot_be_reconstructed_from_counts():
    counts = multilabel_util.confusion_counts(np.asarray(Y, dtype=bool), np.asarray(S) >= 0.5)
    with pytest.raises(ValueError, match="Unknown count metric"):
        multilabel_util.score_counts("AUC", counts, zero_division=0, beta=1)


def test_set_equality_and_labelwise_decisions():
    metric = MultiLabelMetric([[1, 1, 0], [0, 0, 0]], [[1, 0, 0], [0, 0, 0]])
    assert metric.SAS() == metric.EMR() == metric.accuracy_score() == 0.5
    assert metric.AS(normalize=False) == 1
    assert metric.ZOL(normalize=False, sample_weight=[5, 1]) == 5
    assert metric.HML() == pytest.approx(1 / 6)
    assert metric.HAS() == pytest.approx(5 / 6)
    assert metric.F1S(average="samples") == pytest.approx(1 / 3)
    assert metric.F1S(average="samples", zero_division=1) == pytest.approx(5 / 6)
    np.testing.assert_array_equal(metric.CM(samplewise=True), [[[1, 0], [1, 1]], [[3, 0], [0, 0]]])


def test_threshold_and_label_order_overrides():
    metric = MultiLabelMetric(Y, S, threshold=[0.8, 0.3, 0.7], labels=["cat", "dog", "bird"])
    assert metric.RS(average=None) == {"cat": 1, "dog": 1, "bird": 0}
    assert metric.RS(threshold=0.5, average=None, labels=[5, 4, 3]) == {5: 1, 4: 0.5, 3: 1}
    assert metric.AS(y_pred=Y) == 1
    assert metric.AS() == pytest.approx(2 / 3)
    assert metric.FBS(beta=0) == metric.PS()
    assert metric.FBS(beta=1e200) == metric.RS()
    assert metric.FBS(beta=2) == metric.F2S()


@pytest.mark.parametrize("name", ["LRAP", "LRL", "CE", "OE", "P", "R", "NDCG", "APS", "AUC", "BCE", "BSL"])
def test_score_metrics_ignore_decision_threshold(name):
    low = MultiLabelMetric(Y, S, threshold=0.2)
    high = MultiLabelMetric(Y, S, threshold=0.95)
    assert getattr(low, name)() == getattr(high, name)()


@pytest.mark.parametrize("name", ["AS", "ZOL", "HML", "HAS", "LRAP", "LRL", "CE", "OE", "P", "R", "NDCG", "BCE", "BSL"])
def test_raw_scores_and_sample_weights(name):
    method = getattr(MultiLabelMetric(Y, S), name)
    separate = [getattr(MultiLabelMetric([y], [s]), name)() for y, s in zip(Y, S)]
    np.testing.assert_allclose(method(multi_output="raw_values"), separate)
    assert method(sample_weight=[0, 1, 2]) == pytest.approx(np.average(separate, weights=[0, 1, 2]))


def test_unordered_label_sets_inferred_and_explicit_vocabulary():
    metric = MultiLabelMetric([{"b", "a"}, {"c"}, set()], [["a"], ["c", "extra"], []], input_format="labels")
    assert list(metric.F1S(average=None)) == ["a", "b", "c", "extra"]
    assert metric.HML() == pytest.approx(2 / 12)
    assert metric.HML(labels=["unused", "extra", "a", "c", "b"]) == pytest.approx(2 / 15)
    empty = MultiLabelMetric([[]], [set()], labels=["a"], input_format="labels")
    assert empty.AS() == 1
    assert empty.JSI(average="samples") == 0
    assert empty.JSI(average="samples", zero_division=1) == 1
    assert empty.F1S(average="weighted") == 0
    assert empty.F1S(average="weighted", zero_division=1) == 1


@pytest.mark.parametrize("average", ["macro", "weighted", "micro", "samples", None])
def test_sparse_label_counts_and_mixed_input(average):
    hard = np.asarray(S) >= 0.5
    options = dict(average=average, sample_weight=[0, 1, 2])
    expected = MultiLabelMetric(Y, hard).F1S(**options)
    sparse_true = sparse.csc_matrix(Y)
    assert MultiLabelMetric(sparse_true, S).F1S(**options) == expected
    assert MultiLabelMetric(Y, sparse.csr_array(hard)).F1S(**options) == expected


def test_sparse_wide_vocabulary_keeps_data_sparse(monkeypatch):
    def disallow_dense(*args, **kwargs):
        pytest.fail("Sparse indicator inputs were densified.")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", disallow_dense)
    truth = sparse.csr_matrix(([1, 1], ([0, 1], [0, 100000])), shape=(2, 100001))
    metric = MultiLabelMetric(truth, truth)
    assert metric.F1S(average="micro") == 1
    assert metric.AS() == 1


@pytest.mark.parametrize("convert", [np.asarray, sparse.csr_matrix])
def test_weighted_counts_distinguish_zero_and_tiny_support(convert):
    target = convert([[1, 1], [1, 1], [1, 1], [1, 0]])
    predicted = convert([[1, 0], [0, 0], [1, 1], [0, 0]])
    metric = MultiLabelMetric(target, predicted)
    weights = [0.1, 0.2, 0.3, 1e-18]
    np.testing.assert_array_equal(metric.CM(sample_weight=weights)[:, 0, 0], [0, 1e-18])
    assert metric.SS(average=None, sample_weight=weights) == {0: 0.0, 1: 1.0}
    assert metric.MCC(sample_weight=[1e308] * 4) == pytest.approx(metric.MCC())


def test_score_ties_and_constant_targets():
    metric = MultiLabelMetric([[0, 1, 1]], [[1, 1, 1]])
    assert metric.CE() == 3
    assert metric.LRAP() == pytest.approx(2 / 3)
    assert metric.LRL() == 1
    assert metric.OE() == 1
    assert metric.P(k=2) == 0.5
    assert metric.R(k=2) == 0.5
    assert metric.NDCG(k=1) == pytest.approx(2 / 3)
    assert metric.AUC(average="samples") == 0.5
    empty = MultiLabelMetric([[0, 0], [1, 1]], [[-2, 1], [2, 4]])
    assert empty.LRAP() == 1
    assert empty.LRL() == 0
    assert empty.APS(average="samples") == 0.5
    assert empty.AUC(average="samples", zero_division=1) == 1
    np.testing.assert_array_equal(empty.CE(multi_output="raw_values"), [0, 2])
    np.testing.assert_array_equal(empty.OE(multi_output="raw_values"), [1, 0])


def test_zero_weight_and_integer_scores():
    large = 2 ** 53
    metric = MultiLabelMetric([[0, 1], [1, 0]], [[large, large + 1], [large + 1, large]])
    assert metric.APS() == metric.AUC() == metric.LRAP() == 1
    assert metric.LRL() == metric.OE() == 0
    assert metric.CE() == 1
    assert metric.APS(sample_weight=[1, 0]) == 0.5
    assert metric.AUC(sample_weight=[1, 0]) == 0
    assert metric.AUC(sample_weight=[1, 0], zero_division=1) == 1


def test_independent_probability_endpoints():
    metric = MultiLabelMetric([[1, 0], [1, 1]], [[1, 0], [0, 0]])
    assert metric.BCE() == pytest.approx(-np.log(np.finfo(float).eps) / 2)
    assert metric.BSL() == 0.5
    assert metric.BCE(y_pred=[[0.5, 0.5], [0.5, 0.5]]) == pytest.approx(np.log(2))


@pytest.mark.parametrize("target, prediction", [
    (None, None), ([], []), ([1], [1]), ([[]], [[]]), ([[1, 2]], [[1, 0]]), ([[1]], [[1, 0]]),
    ([[0]], [[np.nan]]), ([[np.inf]], [[1]]), ([[0]], [["a"]]), ([[0]], sparse.csr_matrix([[2]])),
    ([[1], [1, 0]], [[1], [1, 0]]), (np.ones((1, 1, 1)), [[1]]),
])
def test_invalid_indicators(target, prediction):
    with pytest.raises(ValueError):
        MultiLabelMetric(target, prediction).AS()


@pytest.mark.parametrize("target, prediction, labels", [
    ([["x"]], [["y"]], ["x"]), ([[]], [[]], None), ([["x", "x"]], [[]], None),
    ([["x"]], [[], []], None), ([1], [1], None), ([[None]], [[]], None), ([], [], None),
    ([[1]], [[1]], [1, 1]), ([[1]], [[1]], set([1, 2])), ([[1]], [[1]], []),
])
def test_invalid_label_collections(target, prediction, labels):
    with pytest.raises(ValueError):
        MultiLabelMetric(target, prediction, labels=labels, input_format="labels").F1S()


@pytest.mark.parametrize("name, params", [
    ("R", {"k": 4}), ("P", {"k": 0}), ("NDCG", {"k": True}), ("OE", {"multi_output": "unknown"}),
    ("PS", {"average": "binary"}), ("AUC", {"average": "unknown"}), ("PS", {"zero_division": 2}),
    ("FBS", {"beta": -1}), ("FBS", {"beta": True}), ("FBS", {"beta": np.inf}),
    ("AS", {"threshold": [0.5]}), ("AS", {"threshold": False}), ("F1S", {"threshold": np.nan}),
    ("HML", {"sample_weight": [1]}), ("CE", {"sample_weight": [1, -1, 1]}), ("CE", {"sample_weight": [0, 0, 0]}),
    ("AS", {"normalize": False, "multi_output": "raw_values"}), ("AS", {"labels": ["a", "b"]}),
    ("BCE", {"y_pred": np.full((3, 3), 2)}), ("BSL", {"y_pred": np.full((3, 3), -1)}),
])
def test_invalid_settings(name, params):
    with pytest.raises(ValueError):
        getattr(MultiLabelMetric(Y, S), name)(**params)


def test_incompatible_inputs():
    with pytest.raises(ValueError, match="input_format"):
        MultiLabelMetric(Y, S, input_format="unknown").AS()
    with pytest.raises(ValueError, match="dense"):
        MultiLabelMetric([["a"]], [["a"]], input_format="labels").APS()
    with pytest.raises(ValueError, match="threshold"):
        MultiLabelMetric([["a"]], [["a"]], input_format="labels", threshold=0).AS()
