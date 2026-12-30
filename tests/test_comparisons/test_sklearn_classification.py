#!/usr/bin/env python
# Created by "Thieu" at 16:14, 07/02/2024 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    top_k_accuracy_score,
    f1_score,
    fbeta_score,
    hinge_loss,
    jaccard_score,
    precision_score,
    recall_score,
)

from permetrics import ClassificationMetric


def is_close_enough(x1, x2, eps=1e-5):
    if abs(x1 - x2) <= eps:
        return True
    return False


@pytest.fixture(scope="module")  # scope: Call only 1 time at the beginning
def data():
    y_true1 = np.array([0, 1, 0, 0, 1, 0, 0, 1, 1, 0])
    y_pred1 = np.array([0, 1, 0, 0, 0, 1, 0, 0, 0, 1])
    cm1 = ClassificationMetric(y_true=y_true1, y_pred=y_pred1)

    # Example one-hot encoded y_true and y_pred
    y_true2 = np.array(
        [
            [0, 1, 0],  # Class 1
            [1, 0, 0],  # Class 0
            [0, 0, 1],  # Class 2
            [0, 1, 0],  # Class 1
            [0, 0, 1],
        ]
    )  # Class 2
    y_pred2 = np.array(
        [
            [0.1, 0.8, 0.1],  # Predicted probabilities for Class 1, Class 0, Class 2
            [0.7, 0.2, 0.1],
            [0.2, 0.3, 0.5],
            [0.3, 0.6, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    cm2 = ClassificationMetric(y_true=y_true2, y_pred=y_pred2)

    y_true3 = np.array([0, 1, 2, 0, 2])  # Class 2
    y_pred3 = np.array(
        [
            [0.1, 0.8, 0.1],  # Predicted probabilities for Class 1, Class 0, Class 2
            [0.7, 0.2, 0.1],
            [0.2, 0.3, 0.5],
            [0.3, 0.6, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    cm3 = ClassificationMetric(y_true=y_true3, y_pred=y_pred3)
    return (y_true1, y_pred1), (y_true2, y_pred2), (y_true3, y_pred3), cm1, cm2, cm3


def test_AS(data):
    (y_true1, y_pred1), (y_true2, y_pred2), (y_true3, y_pred3), cm1, cm2, cm3 = data
    res11 = cm1.PS(average="micro")
    res12 = accuracy_score(y_true1, y_pred1)
    assert is_close_enough(res11, res12)

    # res21 = cm2.PS(average="micro")
    # res22 = accuracy_score(y_true2, y_pred2)      # ValueError: Classification metrics can't handle a mix of multiclass and continuous-multioutput targets
    # assert is_close_enough(res21, res22)

    # res31 = cm3.PS(average="micro")
    # res32 = accuracy_score(y_true3, y_pred3)      # ValueError: Classification metrics can't handle a mix of multiclass and continuous-multioutput targets
    # assert is_close_enough(res31, res32)


def test_F1S(data):
    (y_true1, y_pred1), (y_true2, y_pred2), (y_true3, y_pred3), cm1, cm2, cm3 = data
    res11 = cm1.F1S(average="micro")
    res12 = f1_score(y_true1, y_pred1, average="micro")
    assert is_close_enough(res11, res12)

    res11 = cm1.F1S(average="macro")
    res12 = f1_score(y_true1, y_pred1, average="macro")
    assert is_close_enough(res11, res12)


def test_FBS(data):
    (y_true1, y_pred1), (y_true2, y_pred2), (y_true3, y_pred3), cm1, cm2, cm3 = data
    res11 = cm1.FBS(average="micro", beta=1.5)
    res12 = fbeta_score(y_true1, y_pred1, average="micro", beta=1.5)
    assert is_close_enough(res11, res12)

    res11 = cm1.FBS(average="macro", beta=2.0)
    res12 = fbeta_score(y_true1, y_pred1, average="macro", beta=2.0)
    assert is_close_enough(res11, res12)


def test_PS(data):
    (y_true1, y_pred1), (y_true2, y_pred2), (y_true3, y_pred3), cm1, cm2, cm3 = data
    res11 = cm1.PS(average="micro")
    res12 = precision_score(y_true1, y_pred1, average="micro")
    assert is_close_enough(res11, res12)

    res11 = cm1.PS(average="macro")
    res12 = precision_score(y_true1, y_pred1, average="macro")
    assert is_close_enough(res11, res12)


def test_RS(data):
    (y_true1, y_pred1), (y_true2, y_pred2), (y_true3, y_pred3), cm1, cm2, cm3 = data
    res11 = cm1.RS(average="micro")
    res12 = recall_score(y_true1, y_pred1, average="micro")
    assert is_close_enough(res11, res12)

    res11 = cm1.RS(average="macro")
    res12 = recall_score(y_true1, y_pred1, average="macro")
    assert is_close_enough(res11, res12)


@pytest.mark.parametrize("adjusted", [True, False])
def test_balanced_accuracy(adjusted):
    target = ["b", "b", "b", "a", "c", "c"]
    pred = ["a", "b", "b", "b", "c", "a"]
    expected = balanced_accuracy_score(target, pred, adjusted=adjusted)
    assert ClassificationMetric(target, pred).BAS(adjusted=adjusted) == pytest.approx(expected)


@pytest.mark.parametrize("scores", [[0.7, 0.9, 0.9, 0.1, 0.3], [3, 1, 1, 3, -1], [1] * 5])
def test_average_precision_tied_scores(scores):
    y = ["cat", "dog", "cat", "dog", "cat"]
    expected = average_precision_score(y, scores, pos_label="cat")
    assert ClassificationMetric(y, scores).APS(pos_label="cat") == pytest.approx(expected)


@pytest.mark.parametrize("average", ["macro", "weighted", "micro", None])
def test_multiclass_average_precision(average):
    y = np.array([0, 0, 0, 1, 2, 1])
    scores = np.array([[4, 1, 2], [1, 3, 1], [1, 1, 0], [1, 2, 0], [3, 0, 3], [1, 3, 4]])
    indicators = np.eye(3)[y]
    expected = average_precision_score(indicators, scores, average=average)
    result = ClassificationMetric(indicators, scores).APS(average=average)
    if average is None:
        result = [result[c] for c in range(3)]
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("normalize", [True, False])
def test_top_k_accuracy_with_ties(k, normalize):
    target = [0, 0, 2, 1, 2]
    scores = [[5, 5, 5], [1, 1, 0], [0, 3, 4], [4, 1, 2], [2, 2, 2]]
    expected = top_k_accuracy_score(target, scores, k=k, normalize=normalize)
    assert ClassificationMetric(target, scores).TKAS(k=k, normalize=normalize) == expected


def test_hinge_loss_with_negative_scores():
    y = [0, 1, 2, 1]
    scores = np.array([[0.5, -2, -1], [-3, -1, -2.5], [1, 0, -0.5], [-1, 0.2, -4]])
    assert ClassificationMetric(y, scores).HGL() == pytest.approx(hinge_loss(y, scores))


@pytest.mark.parametrize("labels", [[1, 2], [2], [0, 1, 2, 3]])
def test_micro_average_over_selected_labels(labels):
    y_true = [0, 1, 2, 0, 1, 2, 3, 3, 0, 1, 2, 0]
    y_pred = [0, 2, 1, 0, 1, 2, 3, 1, 0, 1, 0, 2]
    metric = ClassificationMetric(y_true, y_pred)
    options = {"labels": labels, "average": "micro"}
    assert metric.PS(**options) == pytest.approx(precision_score(y_true, y_pred, **options))
    assert metric.RS(**options) == pytest.approx(recall_score(y_true, y_pred, **options))
    assert metric.F1S(**options) == pytest.approx(f1_score(y_true, y_pred, **options))
    assert metric.FBS(beta=1.5, **options) == pytest.approx(fbeta_score(y_true, y_pred, beta=1.5, **options))
    assert metric.JSI(**options) == pytest.approx(jaccard_score(y_true, y_pred, **options))


def test_micro_average_rejects_unknown_labels():
    with pytest.raises(ValueError, match="Specified labels do not exist"):
        ClassificationMetric(["cat", "dog"], ["dog", "dog"]).PS(labels=["bird"], average="micro")
