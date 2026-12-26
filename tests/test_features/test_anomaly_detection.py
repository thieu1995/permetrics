"""Anomaly scores, budget constraints, temporal semantics and input validation."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from permetrics import AnomalyDetectionMetric, Evaluator
from permetrics.utils.anomaly_detection_util import event_bounds


Y = [0, 1, 1, 1, 0, 1, 0, 0]
S = [0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1]
# TP=2, FP=1, FN=2, TN=3. Both real events are hit, one with a one-step delay.
CASES = {
    "AS": 5 / 8, "PS": 2 / 3, "RS": 1 / 2, "F1S": 4 / 7, "FBS": 10 / 19,
    "SS": 3 / 4, "FPR": 1 / 4, "FNR": 1 / 2, "BAS": 5 / 8, "GMS": np.sqrt(3 / 8),
    "MCC": 1 / np.sqrt(15), "JSI": 2 / 5,
    "AUC": 13 / 16, "PAUC": 14 / 19, "APS": 41 / 48, "PRAUC": 401 / 480, "BF1": 4 / 5,
    "PAK": 3 / 4, "RAK": 3 / 4, "F1K": 3 / 4, "LIFT": 1.5,
    "EP": 1, "ER": 1, "EF1": 1, "CF1": 4 / 5, "MTTD": 1 / 2,
    "RP": 3 / 4, "RR": 2 / 3, "RF1": 12 / 17, "RFBS": 15 / 22,
    "PAP": 4 / 5, "PAR": 1, "PAF1": 8 / 9, "AUPAF1": 128 / 189,
    "RAUCROC": 13 / 16, "RAUCPR": 401 / 480, "VUSROC": 13 / 16, "VUSPR": 401 / 480,
}
PARAMS = {
    "FBS": {"beta": 2}, "RFBS": {"beta": 2},
    "RAUCROC": {"buffer_size": 0}, "RAUCPR": {"buffer_size": 0},
    "VUSROC": {"max_buffer_size": 1}, "VUSPR": {"max_buffer_size": 1},
}


@pytest.mark.parametrize("name, expected", CASES.items())
def test_short_and_long_names(name, expected):
    metric = AnomalyDetectionMetric(Y, S)
    method = getattr(metric, name)
    assert method(**PARAMS.get(name, {})) == pytest.approx(expected)
    result = metric.get_metric_by_name(method.__name__, PARAMS.get(name))
    assert result[method.__name__] == pytest.approx(expected)
    assert set(metric.get_support(name, verbose=False)) == {"type", "range", "best"}


def test_registry_and_evaluator_api(capsys):
    metric = AnomalyDetectionMetric(Y, S)
    assert isinstance(metric, Evaluator)
    assert set(metric.get_support("all", verbose=False)) == set(CASES)
    assert metric.get_support("MTTD")["type"] == "min"
    assert "MTTD" in capsys.readouterr().out
    with pytest.raises(ValueError):
        metric.get_support("missing")
    params = {name: PARAMS.get(name) for name in CASES}
    assert metric.get_metrics_by_dict(params) == pytest.approx(CASES)
    assert metric.get_metrics_by_list_names(list(params), list(params.values())) == pytest.approx(CASES)
    assert metric.get_metrics_by_list_names(["PS", "ER"]) == {"PS": 2 / 3, "ER": 1}
    np.testing.assert_array_equal(metric.CM(), [[3, 1], [2, 2]])


@pytest.mark.parametrize("name", CASES)
def test_orientation_and_panel_independence(name):
    targets = np.column_stack((Y, Y[::-1]))
    scores = np.column_stack((S, S[::-1]))
    panel = AnomalyDetectionMetric(targets, -scores, higher_is_anomaly=False, threshold=[-0.5, -0.75])
    expected = [getattr(AnomalyDetectionMetric(y, s, threshold=t), name)()
                for y, s, t in zip(targets.T, scores.T, [0.5, 0.75])]
    np.testing.assert_allclose(getattr(panel, name)(), expected)
    assert getattr(panel, name)(multi_output="uniform_average") == pytest.approx(np.mean(expected))
    assert getattr(panel, name)(multi_output=[1, 3]) == pytest.approx(np.average(expected, weights=[1, 3]))


def test_threshold_and_data_overrides():
    metric = AnomalyDetectionMetric(Y, S)
    assert metric.RS(threshold=0.4) == 0.75
    assert metric.RS() == 0.5
    assert metric.RS(y_pred=Y) == 1
    assert metric.best_f1_threshold() == 0.2
    assert metric.F1S(threshold=metric.best_f1_threshold()) == metric.BF1()
    assert AnomalyDetectionMetric().RS([True], [False]) == 0
    assert AnomalyDetectionMetric([1, 0], [-1, 1], threshold=0, higher_is_anomaly=False).F1S() == 1


def test_independent_thresholds_and_matrices():
    target = np.column_stack((Y, Y))
    scores = np.column_stack((S, Y))
    metric = AnomalyDetectionMetric(target, scores, multi_output="uniform_average")
    assert metric.AUC() == pytest.approx((13 / 16 + 1) / 2)
    np.testing.assert_array_equal(metric.CM(), [[[3, 1], [2, 2]], [[4, 0], [0, 4]]])
    np.testing.assert_array_equal(metric.best_f1_threshold(), [0.2, 1])
    assert metric.F1S(threshold=metric.best_f1_threshold()) == metric.BF1()


def test_stable_budget_and_grouped_curve_ties():
    metric = AnomalyDetectionMetric([0, 1, 1, 0], [5, 5, 5, 5])
    assert metric.PAK(k=1) == 0
    assert metric.RAK(k=2) == 0.5
    assert metric.F1K(k=3) == 4 / 5
    assert metric.LIFT(k=3) == 4 / 3
    assert metric.AUC() == metric.APS() == metric.PAUC() == 0.5
    assert metric.PRAUC() == 0.75
    assert metric.BF1() == 2 / 3
    # F1 ties at one and four alerts. Pick the stricter cutoff.
    assert AnomalyDetectionMetric([1, 0, 0, 1], [8, 7, 6, 5]).best_f1_threshold() == 8


def test_unsigned_scores_keep_order_above_float_precision():
    values = np.array([2 ** 63 + 1, 2 ** 63, 2 ** 63 + 2], dtype=np.uint64)
    metric = AnomalyDetectionMetric([1, 0, 1], values, threshold=values[0])
    assert metric.AUC() == metric.APS() == metric.F1S() == metric.PAK() == 1
    assert metric.best_f1_threshold() == 2 ** 63 + 1
    assert metric.F1S(threshold=metric.best_f1_threshold()) == 1
    assert AnomalyDetectionMetric([0, 1, 0], values, higher_is_anomaly=False).PAK(k=1) == 1


def test_distinct_events_at_the_edges_and_partial_detection():
    target = [1, 1, 0, 0, 1, 0, 1, 1]
    metric = AnomalyDetectionMetric(target, [0, 1, 0, 1, 0, 0, 0, 1])
    starts, ends = event_bounds(np.array(target, dtype=bool))
    np.testing.assert_array_equal(starts, [0, 4, 6])
    np.testing.assert_array_equal(ends, [2, 5, 8])
    assert metric.EP() == metric.ER() == metric.EF1() == 2 / 3
    assert metric.MTTD() == 1
    assert metric.PAR() == 4 / 5
    assert metric.RR(alpha=1) == 2 / 3


def test_fragmented_and_merged_alerts():
    # Two alerts touch the same true event. Reverse the inputs to test merging.
    event = [1, 1, 1, 1, 1]
    split = [1, 0, 1, 0, 0]
    metric = AnomalyDetectionMetric(event, split)
    assert metric.ER() == metric.EP() == 1
    assert metric.RR(cardinality="one") == 2 / 5
    assert metric.RR() == 1 / 5
    assert metric.RR(alpha=0.5) == pytest.approx(0.6)
    assert metric.RP(split, event) == 1 / 5
    assert metric.RFBS(beta=0) == 1
    assert metric.RF1(split, event, precision_alpha=1) == 1
    assert metric.RFBS(beta=2, alpha=1) == 1
    assert metric.RF1(y_pred=[0] * 5) == 0


def test_position_bias_and_adjacent_intervals():
    metric = AnomalyDetectionMetric([1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 1])
    assert metric.RR(bias="front") == pytest.approx(9 / 15)
    assert metric.RR(bias="middle") == pytest.approx(3 / 9)
    assert metric.RR(bias="back") == pytest.approx(3 / 15)
    assert metric.RP() == 0.5
    assert metric.RF1(precision_bias="front", bias="middle") == pytest.approx(0.4)
    assert metric.EP() == 0.5
    assert metric.ER(y_pred=[0, 0, 0, 0, 0, 1]) == 0


def test_point_adjustment_strict_cutoff_and_exact_integral():
    target = [1, 1, 0, 1, 1, 1, 1, 0]
    alerts = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    metric = AnomalyDetectionMetric(target, alerts)
    assert metric.PAF1() == 12 / 13
    assert metric.PAF1(k=25) == 6 / 10
    assert metric.PAF1(k=50) == metric.PAF1(k=100) == metric.F1S()
    assert metric.AUPAF1() == pytest.approx(0.25 * 12 / 13 + 0.25 * 6 / 10 + 0.5 * 4 / 9)
    np.testing.assert_array_equal(alerts, [1, 0, 1, 0, 0, 1, 0, 0])


def test_empty_events_and_undefined_scores():
    metric = AnomalyDetectionMetric([0, 0], [0, 0])
    for key in ["PS", "RS", "F1S", "FNR", "MCC", "AUC", "PAUC", "APS", "PRAUC", "PAK", "RAK",
                "F1K", "LIFT", "EP", "ER", "EF1", "RP", "RR", "RF1", "PAF1", "AUPAF1", "RAUCROC", "VUSPR"]:
        assert getattr(metric, key)() == 0
        assert getattr(metric, key)(zero_division=1) == 1
    assert metric.RAK(k=1, zero_division=1) == metric.LIFT(k=1, zero_division=1) == 1
    assert np.isinf(metric.MTTD())
    assert np.isinf(metric.MTTD(y_true=[1, 0]))
    assert metric.PAF1(y_pred=[1, 1]) == metric.AUPAF1(y_pred=[1, 1]) == 0
    assert metric.MTTD([[1, 1]], [[0, 1]], multi_output=[0, 1]) == 0


def test_all_anomalies_and_one_sample():
    metric = AnomalyDetectionMetric([[1]], [1])
    assert metric.AUC() == metric.FPR() == metric.VUSROC() == 0
    assert metric.APS() == metric.PRAUC() == metric.RAUCPR() == metric.VUSPR() == 1
    assert metric.RP() == metric.RR() == metric.PAF1() == metric.AUPAF1() == 1
    assert metric.MTTD() == 0


def _direct_buffer_areas(target, scores, width):
    """Slow threshold sweep using explicit extension of each half-open run."""
    radius = width // 2
    labels = target.astype(float)
    windows = []
    for start, end in zip(*event_bounds(target)):
        window = slice(max(start - radius, 0), min(end + radius, len(target)))
        windows.append(window)
        for t in range(window.start, window.stop):
            distance = max(start - t, t - end + 1, 0)
            if distance:
                labels[t] = max(labels[t], 1 - (1 - 1 / np.sqrt(2)) * distance / radius)
    positives = (labels.sum() + target.sum()) / 2
    fpr, recall, precision = [0], [0], [1]
    for threshold in sorted(set(scores), reverse=True):
        pred = scores >= threshold
        tp = labels[pred].sum()
        fraction = np.mean([pred[window].any() for window in windows])
        recall.append(min(1, tp / positives) * fraction)
        fpr.append((pred.sum() - tp) / (len(target) - positives))
        precision.append(tp / pred.sum())
    roc = trapezoid(recall + [1], fpr + [1])
    return roc, trapezoid(precision, recall)


@pytest.mark.parametrize("size", [0, 1, 2, 3, 4, 7, 24])
def test_buffer_areas_match_direct_definition(size):
    # The widest buffers overlap and extend past both boundaries. Scores are tied.
    target = np.array([1, 0, 0, 1, 1, 0, 1, 0, 0, 1], dtype=bool)
    scores = np.array([1, 7, 3, 3, 6, 9, 2, 0, 1, 4])
    metric = AnomalyDetectionMetric(target, scores)
    areas = [_direct_buffer_areas(target, scores, width) for width in range(size + 1)]
    np.testing.assert_allclose([metric.RAUCROC(buffer_size=size), metric.RAUCPR(buffer_size=size)], areas[-1])
    np.testing.assert_allclose([metric.VUSROC(max_buffer_size=size), metric.VUSPR(max_buffer_size=size)], np.mean(areas, axis=0))


def test_range_areas_include_existence_reward_and_all_thresholds():
    target = np.zeros(400, dtype=bool)
    target[[1, 2, 300, 301]] = True
    scores = np.arange(400)
    metric = AnomalyDetectionMetric(target, scores)
    assert metric.RAUCROC(buffer_size=0) < metric.AUC()
    assert metric.RAUCROC() == metric.RAUCROC(buffer_size=2)
    assert metric.VUSPR() == metric.VUSPR(max_buffer_size=4)
    expected = _direct_buffer_areas(target, scores, 2)
    np.testing.assert_allclose([metric.RAUCROC(), metric.RAUCPR()], expected)


@pytest.mark.parametrize("true, pred", [
    ([], []), (None, None), (0, 0), ([0], [1, 2]), ([[0, 1]], [1, 2]),
    ([[[0]]], [[[0]]]), ([1, 2], S[:2]), ([-1, 1], S[:2]), ([0.2], [1]),
    ([1], [1j]), ([np.nan], [1]), ([1], [np.inf]), ([0], ["0"]),
])
def test_invalid_inputs(true, pred):
    with pytest.raises(ValueError):
        AnomalyDetectionMetric(true, pred).F1S()


@pytest.mark.parametrize("name, params", [
    ("PS", {"zero_division": 2}), ("AS", {"threshold": [0.1, 0.3]}), ("PS", {"threshold": np.nan}),
    ("ER", {"multi_output": [1, 2]}), ("F1S", {"multi_output": "invalid"}), ("AS", {"multi_output": [0]}),
    ("RF1", {"multi_output": [-1]}), ("FBS", {"beta": -2}), ("RFBS", {"beta": np.inf}),
    ("PAUC", {"max_fpr": 0}), ("PAUC", {"max_fpr": 1.01}), ("PAUC", {"max_fpr": True}),
    ("RAK", {"k": 0}), ("PAK", {"k": True}), ("F1K", {"k": 9}), ("LIFT", {"k": 1.5}),
    ("RR", {"alpha": 1.5}), ("RP", {"cardinality": "other"}), ("RF1", {"bias": "left"}),
    ("RF1", {"precision_alpha": -1}), ("RFBS", {"precision_bias": "left"}),
    ("PAF1", {"k": -1}), ("PAP", {"k": 101}), ("PAR", {"k": np.nan}),
    ("RAUCROC", {"buffer_size": -1}), ("RAUCPR", {"buffer_size": True}),
    ("VUSROC", {"max_buffer_size": -1}), ("VUSPR", {"max_buffer_size": 0.5}),
])
def test_invalid_parameters(name, params):
    with pytest.raises(ValueError):
        getattr(AnomalyDetectionMetric(Y, S), name)(**params)


def test_invalid_direction():
    with pytest.raises(ValueError, match="higher_is_anomaly"):
        AnomalyDetectionMetric(Y, S, higher_is_anomaly="lower")
