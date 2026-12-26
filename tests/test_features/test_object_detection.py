"""Detection point and curve scores with duplicate, missing and spurious boxes."""

import numpy as np
import pytest

from permetrics import ObjectDetectionMetric


A, B = [0, 0, 4, 4], [6, 6, 8, 8]
TRUTH = {"boxes": [A, B]}
PRED = {"boxes": [A, A, B], "scores": [0.8, 0.9, 0.6]}
EMPTY = {"boxes": []}


def test_duplicates_confidence_and_caps():
    metric = ObjectDetectionMetric(TRUTH, PRED, score_threshold=0.7)
    assert metric.PS() == metric.RS() == metric.F1S() == metric.MR() == 0.5
    assert metric.MIOU() == metric.FPPI() == 1
    assert metric.FBS(score_threshold=0, beta=2) == pytest.approx(10 / 11)
    assert metric.FBS(score_threshold=0, beta=1e180) == metric.RS(score_threshold=0)
    assert metric.AP() == metric.AP50() == metric.AP75() == pytest.approx((51 + 50 * 2 / 3) / 101)
    assert metric.VOCAP() == pytest.approx(5 / 6)
    assert metric.AR() == metric.AR10() == 1
    assert metric.AR1() == metric.AR(max_detections=2) == 0.5
    assert metric.AP(max_detections=1) == pytest.approx(51 / 101)
    assert metric.MAP() == pytest.approx(metric.AP())
    assert metric.PS(score_threshold=1) == 0


def test_overlaps_and_coordinate_formats():
    metric = ObjectDetectionMetric({"boxes": [A]}, {"boxes": [[0, 0, 4, 2]], "scores": [1]})
    assert metric.MIOU() == 0.5
    assert metric.AP50() == 1
    assert metric.AP75() == metric.PS(iou_threshold=0.6) == 0
    assert metric.MAP() == metric.AR() == 0.1
    assert metric.MAP(iou_thresholds=[0.5, 0.6]) == 0.5
    assert metric.AP(iou_threshold=0.8) == 0
    for fmt, box in [("xyxy", B), ("xywh", [6, 6, 2, 2]), ("cxcywh", [7, 7, 2, 2])]:
        np.testing.assert_array_equal(metric.box_iou([box], [A, box], fmt), [[0, 1]])


def test_image_and_class_boundaries():
    actual = [dict(TRUTH, labels=[1, 2]), EMPTY]
    pred = [{"boxes": [A, B], "labels": [1, 3], "scores": [1, 1]}, {"boxes": [B], "labels": [2], "scores": [1]}]
    metric = ObjectDetectionMetric(actual, pred)
    assert metric.RS(average=None) == {1: 1, 2: 0, 3: 0}
    assert metric.RS(average="macro") == 1 / 3
    assert metric.RS() == 0.5
    assert metric.FPPI() == 1
    assert metric.AP(average=None) == {1: 1, 2: 0}
    assert metric.MAP() == 0.5


def test_empty_records_and_score_ties():
    metric = ObjectDetectionMetric(EMPTY, EMPTY)
    assert set(metric.get_metrics_by_list_names(list(metric.SUPPORT)).values()) == {0}
    assert metric.MR(TRUTH) == 1
    assert metric.AP(TRUTH) == 0
    assert metric.AP({"boxes": [A]}, {"boxes": [B, A], "scores": [1, 1]}) == 0.5


@pytest.mark.parametrize("kwargs", [
    {"box_format": "bad"}, {"y_true": []}, {"y_true": [{}]}, {"y_true": [TRUTH, EMPTY]},
    {"y_true": {"boxes": [A], "iscrowd": [1]}}, {"y_true": {"boxes": [A], "labels": []}},
    {"y_pred": TRUTH}, {"y_pred": {"boxes": [[0, 0, 0, 1]]}}, {"y_true": {"boxes": [[0, 1]]}},
    {"max_detections": -1}, {"iou_threshold": np.nan}, {"score_threshold": np.inf}
])
def test_invalid_records(kwargs):
    with pytest.raises(ValueError):
        ObjectDetectionMetric(**{**dict(y_true=TRUTH, y_pred=PRED), **kwargs}).PS()


def test_invalid_options():
    metric = ObjectDetectionMetric(TRUTH, PRED)
    with pytest.raises(ValueError):
        metric.FBS(beta=0)
    with pytest.raises(ValueError):
        metric.AR(average="micro")
    with pytest.raises(ValueError):
        metric.MAP(iou_thresholds=[0.5, 0.5])
