"""Query aggregation, retrieval protocols and edge cases for RankingMetric."""

import numpy as np
import pytest

from permetrics import Evaluator, RankingMetric


# Model order is [0, 1, 1, 0, 0]. The relevant items are at ranks two and three.
GRADES = [1, 0, 1, 0, 0]
SCORES = [3, 5, 4, 2, 1]
DISCOUNT = 1 / np.log2(3)
EXPECTED = {
    "P": 2 / 5,
    "R": 1,
    "F1": 4 / 7,
    "HR": 1,
    "RP": 1 / 2,
    "MAP": (1 / 2 + 2 / 3) / 2,
    "MRR": 1 / 2,
    "IP": 2 / 3,
    "IAP": 2 / 3,
    "BPREF": 1 / 2,
    "RBP": 0.2 * (0.8 + 0.8 ** 2),
    "CG": 2,
    "DCG": DISCOUNT + 1 / 2,
    "NDCG": (DISCOUNT + 1 / 2) / (1 + DISCOUNT),
    "ERR": 0.5 / 2 + 0.5 * 0.5 / 3,
    "ARP": 2.5,
    "OPA": 4 / 6,
    "AUC": 4 / 6,
    "KTAU": 2 / np.sqrt(60),
    "SCC": 2.5 / np.sqrt(75),
}


@pytest.mark.parametrize("name, expected", EXPECTED.items())
def test_ranking_metrics(name, expected):
    evaluator = RankingMetric(GRADES, SCORES)
    assert isinstance(evaluator, Evaluator)
    method = getattr(evaluator, name)
    assert isinstance(method(), float)
    assert method() == pytest.approx(expected)
    assert getattr(RankingMetric(), method.__name__)(GRADES, SCORES) == pytest.approx(expected)
    assert evaluator.get_metric_by_name(name) == {name: pytest.approx(expected)}
    assert evaluator.get_support(name, verbose=False)["type"] == ("min" if name == "ARP" else "max")


@pytest.mark.parametrize("name", EXPECTED)
def test_independent_queries_and_weights(name):
    target = [GRADES, [1, 0]]
    prediction = [SCORES, [-1, -3]]
    evaluator = RankingMetric(target, prediction)
    values = getattr(evaluator, name)(multi_output="raw_values")
    separate = [getattr(RankingMetric(y, s), name)() for y, s in zip(target, prediction)]
    np.testing.assert_allclose(values, separate)
    assert getattr(evaluator, name)() == pytest.approx(np.mean(separate))
    assert getattr(evaluator, name)(multi_output=[3, 1]) == pytest.approx(np.average(separate, weights=[3, 1]))


def test_support_and_dispatch(capsys):
    evaluator = RankingMetric(GRADES, SCORES)
    assert RankingMetric.get_support("all").keys() == EXPECTED.keys()
    assert "NDCG" in capsys.readouterr().out
    assert evaluator.get_support("MAP")["best"] == "1"
    with pytest.raises(ValueError, match="support"):
        evaluator.get_support("unsupported")
    assert evaluator.get_metrics_by_list_names(list(EXPECTED)) == pytest.approx(EXPECTED)
    assert evaluator.get_metrics_by_dict({"MAP": {"k": 2}, "MRR": {"k": 1}}) == {"MAP": 0.25, "MRR": 0.0}
    assert evaluator.get_metrics_by_list_names(["P", "R"], [{"k": 1}, {"k": 3}]) == {"P": 0.0, "R": 1.0}


def test_cutoff_denominators_and_relevance_threshold():
    evaluator = RankingMetric([3, 2, 1, 0], [1, 4, 2, 3], relevance_threshold=2)
    assert evaluator.P(k=1) == evaluator.HR(k=1) == 1
    assert evaluator.R(k=1) == evaluator.MAP(k=1) == 0.5
    assert evaluator.MAP(k=1, denominator="min") == 1
    assert evaluator.R(k=1, relevance_threshold=1) == pytest.approx(1 / 3)
    assert evaluator.P(k=np.uint64(8)) == 0.25
    assert evaluator.F1(k=8) == 0.4
    assert evaluator.P(y_pred=[0, 0, 0, 4], k=1) == 0
    assert evaluator.P(k=1) == 1
    assert evaluator.RBP(k=1, p=0) == 1
    assert evaluator.RBP(k=2, p=0.5) == 0.5


def test_interpolation_and_recall_not_reached():
    metric = RankingMetric([1, 0, 0, 1], [4, 3, 2, 1])
    assert metric.IP(recall_level=0.5) == 1
    assert metric.IP(recall_level=1) == 0.5
    assert metric.IP(recall_level=1, k=3) == 0
    assert metric.IAP() == pytest.approx((6 + 5 / 2) / 11)
    assert metric.IAP(k=1) == pytest.approx(6 / 11)


def test_items_keep_unretrieved_positives_out_of_the_result_list():
    metric = RankingMetric(["a", "b", "c"], ["x", "a"], input_format="items")
    assert metric.P() == 0.5
    assert metric.P(k=5) == 0.2
    assert metric.R(k=5) == metric.RP() == pytest.approx(1 / 3)
    assert metric.MAP(k=5) == pytest.approx(1 / 6)
    assert metric.MAP(k=2, denominator="min") == 0.25
    assert metric.MRR() == 0.5
    assert metric.NDCG() == pytest.approx(DISCOUNT / (1 + DISCOUNT + 0.5))
    assert metric.NDCG(k=2) == pytest.approx(DISCOUNT / (1 + DISCOUNT))


def test_graded_judgments_ignore_unjudged_for_bpref_only():
    metric = RankingMetric({"a": 3, "b": 1, "c": 0}, ["x", "b", "c", "a"], input_format="items")
    assert metric.BPREF() == 0.5
    assert metric.BPREF(relevance_threshold=2) == 0
    assert metric.P(k=1) == 0
    assert metric.CG(k=2) == 1
    assert metric.DCG(k=2, gain="exponential") == pytest.approx(DISCOUNT)
    assert metric.NDCG(k=2, gain="exponential") == pytest.approx(DISCOUNT / (7 + DISCOUNT))
    assert metric.BPREF({"a": 2, "b": 1}, ["a"]) == 0.5


def test_zero_weight_excludes_an_undefined_query():
    metric = RankingMetric([[1], [0]], [[1], [0]], force_finite=False)
    assert metric.R(multi_output=[1, 0]) == 1
    assert metric.P(multi_output=[1e308, 1e308]) == 0.5


def test_scaled_gain_handles_extreme_grades():
    metric = RankingMetric([1024, 1024, 1024], [1, 1, 1])
    assert metric.NDCG(gain="exponential") == 1
    assert metric.ERR() == 1
    assert metric.ARP([1e308, 1e308], [2, 1]) == 1.5


def test_items_ragged_empty_and_missing_queries():
    metric = RankingMetric([[1], [2, 3], []], [[], [3, 4], [6]], input_format="items", multi_output="raw_values")
    np.testing.assert_allclose(metric.HR(), [0, 1, 0])
    np.testing.assert_allclose(metric.R(), [0, 0.5, 0])
    np.testing.assert_allclose(metric.MAP(denominator="min"), [0, 0.5, 0])
    np.testing.assert_allclose(metric.MAP(k=1, denominator="min"), [0, 1, 0])
    assert metric.MRR(multi_output="uniform_average") == pytest.approx(1 / 3)
    empty = RankingMetric([], [], input_format="items")
    for name in set(EXPECTED) - {"ARP", "OPA", "KTAU", "SCC", "AUC"}:
        assert getattr(empty, name)() == 0


@pytest.mark.parametrize("name", ["ARP", "OPA", "KTAU", "SCC", "AUC"])
def test_full_candidate_metrics_require_scores(name):
    with pytest.raises(ValueError, match="complete candidate"):
        getattr(RankingMetric([1], [3], input_format="items"), name)()


def test_stable_binary_ties_and_midrank_scores():
    metric = RankingMetric([0, 3, 1], [1, 1, 1])
    assert metric.HR(k=1) == 0
    assert metric.MRR() == 0.5
    assert metric.CG(k=1) == pytest.approx(4 / 3)
    assert metric.DCG(k=1, gain="exponential") == pytest.approx(8 / 3)
    assert metric.NDCG(k=1, ignore_ties=True) == 0
    assert metric.ARP() == 2
    assert metric.OPA() == 0
    assert metric.AUC() == 0.5
    for name in ("KTAU", "SCC"):
        assert np.isnan(getattr(metric, name)(force_finite=False))


def test_cascade_uses_common_grading_scale_and_cutoff():
    metric = RankingMetric([[1, 0], [2, 1]], [[2, 1], [2, 1]])
    np.testing.assert_allclose(metric.ERR(multi_output="raw_values"), [1 / 4, 3 / 4 + (1 / 4) ** 2 / 2])
    assert metric.ERR(k=1) == 0.5
    assert metric.ERR(k=1, max_grade=3) == 0.25
    assert metric.ERR([0, 0], [2, 1]) == 0


@pytest.mark.parametrize("name", ["R", "RP", "MAP", "IP", "IAP", "BPREF", "NDCG", "AUC", "ARP", "OPA", "KTAU", "SCC"])
def test_undefined_queries(name):
    metric = RankingMetric([[0], [1, 0]], [[0], [2, 1]], finite_value=-5)
    method = getattr(metric, name)
    np.testing.assert_allclose(method(multi_output="raw_values"), [-5, 1])
    assert method(finite_value=3) == pytest.approx(2)
    assert np.isnan(method(force_finite=False))
    assert method() == pytest.approx(-2)


@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
def test_large_scores_sort_exactly_without_mutation(dtype):
    top = np.iinfo(dtype).max
    scores = np.array([top - 1, top, np.iinfo(dtype).min], dtype=dtype)
    original = scores.copy()
    metric = RankingMetric([0, 1, 0], scores)
    assert metric.MRR() == metric.OPA() == metric.AUC() == 1
    np.testing.assert_array_equal(scores, original)


@pytest.mark.parametrize("target, prediction", [
    (None, None), ([], []), (1, 2), (np.array(1), [1]),
    ([-1, 0], [0, 1]), ([np.nan], [1]), ([1], [np.inf]), ([0], ["s"]),
    ([1, 0], [0]), ([[0], [1]], [[2]]), ([[[1]]], [[2]]), ([[]], [[]]),
])
def test_invalid_scores(target, prediction):
    with pytest.raises(ValueError):
        RankingMetric(target, prediction).NDCG()


@pytest.mark.parametrize("target, prediction", [
    ([1, 1], [1]), (["a"], ["a", "a"]), ([None], [1]), ({"x": -1}, ["x"]),
    ({"x": np.nan}, ["x"]), (["x"], {"x": 1}), ({"a": 1}, [object()]),
])
def test_invalid_ids(target, prediction):
    with pytest.raises(ValueError):
        RankingMetric(target, prediction, input_format="items").MAP()


@pytest.mark.parametrize("k", [0, -1, 1.5, True, np.bool_(True), "3"])
def test_invalid_cutoff(k):
    with pytest.raises(ValueError, match="k must"):
        RankingMetric(GRADES, SCORES).NDCG(k=k)


@pytest.mark.parametrize("name, params", [
    ("P", {"relevance_threshold": 0}), ("R", {"relevance_threshold": np.nan}), ("MRR", {"relevance_threshold": True}),
    ("NDCG", {"gain": "other"}), ("ERR", {"max_grade": 0.5}), ("ERR", {"max_grade": np.inf}),
    ("MAP", {"denominator": "unknown"}), ("IP", {"recall_level": 1.1}), ("RBP", {"p": 1}),
    ("HR", {"multi_output": [1, 2]}), ("P", {"multi_output": [-1]}), ("R", {"multi_output": [0]}),
    ("P", {"multi_output": [np.nan]}), ("MAP", {"multi_output": "unknown"}),
    ("DCG", {"ignore_ties": "False"}), ("P", {"force_finite": "yes"}), ("NDCG", {"finite_value": np.nan}),
])
def test_invalid_settings(name, params):
    with pytest.raises(ValueError):
        getattr(RankingMetric(GRADES, SCORES), name)(**params)


def test_invalid_input_format_and_gain_overflow():
    with pytest.raises(ValueError, match="input_format"):
        RankingMetric([0], [0], input_format="auto").P()
    with pytest.raises(ValueError, match="gain"):
        RankingMetric([1024], [0]).DCG(gain="exponential")
