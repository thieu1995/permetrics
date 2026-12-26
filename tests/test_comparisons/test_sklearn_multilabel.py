"""Cross-check sample, label and score conventions against scikit-learn."""

import numpy as np
import pytest
from scipy import sparse
from sklearn import metrics as sk
from sklearn.preprocessing import MultiLabelBinarizer

from permetrics import MultiLabelMetric


@pytest.fixture(params=[False, True], ids=["unweighted", "weighted"])
def batch(request):
    rng = np.random.default_rng(746)
    target = rng.integers(0, 2, size=(31, 8))
    # Every sample and label has both outcomes for ROC AUC.
    target[:, 0] = np.arange(len(target)) % 2
    target[:, 1] = 1 - target[:, 0]
    scores = rng.integers(0, 7, size=target.shape) / 6
    weights = rng.uniform(0.1, 2, len(target)) if request.param else None
    return target, scores, weights


def as_array(result, average):
    return list(result.values()) if average is None else result


@pytest.mark.parametrize("average", ["micro", "macro", "weighted", "samples", None])
@pytest.mark.parametrize("name, reference, params", [
    ("PS", sk.precision_score, {}), ("RS", sk.recall_score, {}),
    ("F1S", sk.f1_score, {}), ("F2S", sk.fbeta_score, {"beta": 2}),
    ("FBS", sk.fbeta_score, {"beta": 0.3}), ("JSI", sk.jaccard_score, {}),
])
def test_multilabel_averages(batch, average, name, reference, params):
    target, scores, weights = batch
    method = getattr(MultiLabelMetric(target, scores), name)
    kwargs = {"average": average, "sample_weight": weights, "zero_division": 0}
    expected = reference(target, scores >= 0.5, **kwargs, **params)
    actual = method(**kwargs, **(params if name == "FBS" else {}))
    np.testing.assert_allclose(as_array(actual, average), expected)


@pytest.mark.parametrize("name, reference", [
    ("AS", sk.accuracy_score), ("ZOL", sk.zero_one_loss), ("HML", sk.hamming_loss),
])
def test_set_metrics(batch, name, reference):
    target, scores, weights = batch
    method = getattr(MultiLabelMetric(target, scores), name)
    expected = reference(target, scores >= 0.5, sample_weight=weights)
    assert method(sample_weight=weights) == pytest.approx(expected)


@pytest.mark.parametrize("samplewise", [True, False])
def test_confusion_matrices(batch, samplewise):
    target, scores, weights = batch
    kwargs = {"samplewise": samplewise, "sample_weight": weights}
    expected = sk.multilabel_confusion_matrix(target, scores >= 0.5, **kwargs)
    metric = MultiLabelMetric(sparse.csr_matrix(target), sparse.csc_matrix(scores >= 0.5))
    np.testing.assert_allclose(metric.CM(**kwargs), expected, atol=1e-12)


@pytest.mark.parametrize("name, reference", [("MCC", sk.matthews_corrcoef), ("CKS", sk.cohen_kappa_score)])
def test_binary_agreement_per_label(batch, name, reference):
    target, scores, weights = batch
    expected = [reference(y, p, sample_weight=weights) for y, p in zip(target.T, scores.T >= 0.5)]
    method = getattr(MultiLabelMetric(target, scores), name)
    actual = method(average=None, sample_weight=weights)
    np.testing.assert_allclose(list(actual.values()), expected, atol=1e-12)


@pytest.mark.parametrize("name, reference", [
    ("LRAP", sk.label_ranking_average_precision_score),
    ("CE", sk.coverage_error),
    ("LRL", sk.label_ranking_loss),
])
def test_label_rankings(batch, name, reference):
    target, scores, weights = batch
    method = getattr(MultiLabelMetric(target, scores), name)
    assert method(sample_weight=weights) == pytest.approx(reference(target, scores, sample_weight=weights))


@pytest.mark.parametrize("name, reference", [("APS", sk.average_precision_score), ("AUC", sk.roc_auc_score)])
@pytest.mark.parametrize("average", ["micro", "macro", "weighted", "samples", None])
def test_multilabel_curves(batch, average, name, reference):
    target, scores, weights = batch
    method = getattr(MultiLabelMetric(target, scores), name)
    expected = reference(target, scores, average=average, sample_weight=weights)
    actual = method(average=average, sample_weight=weights)
    np.testing.assert_allclose(as_array(actual, average), expected)


def test_bernoulli_losses(batch):
    target, scores, weights = batch
    probabilities = scores * 0.9 + 0.05
    metric = MultiLabelMetric(target, probabilities)
    for method, reference in [(metric.BCE, sk.log_loss), (metric.BSL, sk.brier_score_loss)]:
        expected = [reference(y, p, sample_weight=weights) for y, p in zip(target.T, probabilities.T)]
        assert method(sample_weight=weights) == pytest.approx(np.mean(expected))


@pytest.mark.parametrize("k", [1, 3, 8])
def test_ndcg_including_ties(batch, k):
    target, scores, weights = batch
    actual = MultiLabelMetric(target, scores).NDCG(k=k, sample_weight=weights)
    assert actual == pytest.approx(sk.ndcg_score(target, scores, k=k, sample_weight=weights))


def test_label_sets_use_the_requested_vocabulary():
    true = [{"cat", "dog"}, {"cat"}, set()]
    pred = [{"dog"}, {"cat", "fish"}, set()]
    labels = ["fish", "dog", "cat", "bird"]
    mlb = MultiLabelBinarizer(classes=labels)
    reference = sk.multilabel_confusion_matrix(mlb.fit_transform(true), mlb.transform(pred))
    metric = MultiLabelMetric(true, pred, labels=labels, input_format="labels")
    np.testing.assert_array_equal(metric.CM(), reference)
