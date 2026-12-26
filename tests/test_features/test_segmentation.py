"""Mask overlap, ignored regions and physical distances on images and volumes."""

import numpy as np
import pytest
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score, jaccard_score, precision_score, recall_score

from permetrics import SegmentationMetric


Y = [[0, 1, 1], [0, 1, 0], [0, 0, 0]]
P = [[0, 0, 1], [0, 1, 1], [0, 1, 0]]


def test_binary_overlap_and_tolerance():
    metric = SegmentationMetric(Y, P)
    expected = {"PA": 6 / 9, "FWIOU": (6 * 4 / 7 + 3 * 2 / 5) / 9, "DICE": 4 / 7, "IOU": 0.4,
                "VOE": 0.6, "PS": 0.5, "RS": 2 / 3, "SS": 2 / 3, "VS": 6 / 7, "RVD": 1 / 3,
                "GDS": 4 / 7, "HD": 1, "HD95": 1, "ASD": 0.5, "ASSD": 3 / 7, "NSD": 1, "BF1": 1}
    assert metric.get_metrics_by_list_names(list(expected)) == pytest.approx(expected)
    assert metric.FBS(beta=2) == pytest.approx(10 / 16)
    assert metric.TI(alpha=1, beta=1) == metric.IOU()
    assert metric.TI(alpha=0, beta=1) == metric.RS()
    assert metric.NSD(tolerance=0) == metric.DICE()
    assert metric.BF1(tolerance=0) == pytest.approx(metric.DICE())


@pytest.mark.parametrize("average", ["macro", "weighted", "micro", None])
@pytest.mark.parametrize("include", [False, True])
def test_multiclass_against_sklearn(average, include):
    rng = np.random.default_rng(42)
    target, pred = rng.integers(0, 4, size=(2, 8, 7))
    target[0] = 255
    pred[0] = 999
    metric = SegmentationMetric(target, pred, ignore_index=255, include_background=include)
    names = [0, 1, 2, 3] if include else [1, 2, 3]
    for name, function in [("DICE", f1_score), ("IOU", jaccard_score), ("PS", precision_score), ("RS", recall_score)]:
        expected = function(target[1:].ravel(), pred[1:].ravel(), labels=names, average=average)
        result = getattr(metric, name)(average=average)
        if average is None:
            assert list(result) == names
            result = list(result.values())
        np.testing.assert_allclose(result, expected)
    assert metric.GDS(weight_type="uniform") == pytest.approx(metric.DICE(average="micro"))
    assert metric.FWIOU() == pytest.approx(jaccard_score(target[1:].ravel(), pred[1:].ravel(), average="weighted"))


@pytest.mark.parametrize("spacing", [(1, 3), (0.25, 0.5, 2)])
def test_surface_distances_against_all_pairs(spacing):
    shape = (7,) * len(spacing)
    target = np.zeros(shape, dtype=bool)
    target[(slice(2, 6),) * len(spacing)] = True
    pred = np.roll(target, 1, axis=-1)
    pred[(0,) * len(spacing)] = True
    metric = SegmentationMetric(target, pred, spacing=spacing)
    edges = [np.argwhere(x & ~binary_erosion(x)) * spacing for x in (pred, target)]
    distances = cdist(*edges)
    a, b = distances.min(axis=1), distances.min(axis=0)
    both = np.r_[a, b]
    assert metric.HD() == pytest.approx(both.max())
    assert metric.HD95() == pytest.approx(np.percentile(both, 95))
    assert metric.ASD() == pytest.approx(a.mean())
    assert metric.ASSD() == pytest.approx(both.mean())
    assert metric.NSD(tolerance=0.1) == pytest.approx(np.mean(both <= 0.1))
    p, r = np.mean(a <= 0.1), np.mean(b <= 0.1)
    assert metric.BF1(tolerance=0.1) == pytest.approx(2 * p * r / (p + r))
    assert metric.HD(spacing=1) < metric.HD()


def test_probabilities_labels_and_missing_classes():
    metric = SegmentationMetric(Y, np.array(Y) * 0.5, threshold=0.5)
    assert metric.DICE() == metric.NSD() == 1
    assert metric.DICE(threshold=0.6) == metric.NSD(threshold=0.6) == 0
    assert np.isinf(metric.HD(threshold=0.6))
    empty = SegmentationMetric([[0]], [[0]], zero_division=1)
    assert empty.DICE() == empty.NSD() == empty.GDS() == 1
    assert empty.ASSD() == 0
    metric = SegmentationMetric([[1, 1, 2]], [[1, 2, 2]], labels=[2, 1, 4])
    assert metric.RS(average=None) == {2: 1.0, 1: 0.5, 4: 0.0}
    assert metric.GDS() == pytest.approx(2 * 1.25 / (0.25 * 3 + 3))
    assert metric.GDS(weight_type="simple") == pytest.approx(3 / 4.5)
    assert SegmentationMetric(Y, P, labels=[5]).IOU(average="weighted") == 0
    assert SegmentationMetric([[1, 0]], [[0, 1]]).BF1(tolerance=0) == 0


def test_ignored_sites_do_not_create_false_detections():
    mask = np.full((3, 3), -1)
    mask[1, 1] = 1
    metric = SegmentationMetric(mask, np.zeros_like(mask), ignore_index=-1)
    assert np.isinf(metric.HD())
    assert metric.PA() == metric.DICE() == 0
    assert metric.HD(y_pred=np.ones_like(mask)) == 0


@pytest.mark.parametrize("args, method, params", [
    ({"y_true": [1]}, "PA", {}), ({"y_pred": [[1]]}, "IOU", {}), ({"labels": []}, "DICE", {}),
    ({"labels": [1, 1]}, "DICE", {}), ({"threshold": 2}, "IOU", {}), ({"spacing": [1]}, "HD", {}),
    ({"spacing": 0}, "ASD", {}), ({"zero_division": 3}, "DICE", {}), ({"include_background": "yes"}, "DICE", {}),
    ({"ignore_index": 0.5}, "PA", {}), ({"y_true": P, "ignore_index": 1, "y_pred": np.full((3, 3), np.nan)}, "HD", {}),
    ({"y_true": np.ones((3, 3)), "ignore_index": 1}, "PA", {}), ({"y_pred": np.full((3, 3), 0.4)}, "IOU", {}),
    ({}, "HD", {"average": "micro"}), ({}, "TI", {"alpha": 0, "beta": 0}), ({}, "BF1", {"tolerance": -1}),
    ({}, "GDS", {"weight_type": "bad"}), ({}, "DICE", {"average": "other"}),
])
def test_validation(args, method, params):
    inputs = dict(y_true=Y, y_pred=P)
    inputs.update(args)
    with pytest.raises(ValueError):
        getattr(SegmentationMetric(**inputs), method)(**params)
