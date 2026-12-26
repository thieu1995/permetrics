"""Tokenization, clipped counts, multi-reference selection and corpus aggregation."""

from math import exp

import numpy as np
import pytest

from permetrics import TextGenerationMetric


def test_bleu_clipping_effective_order_and_smoothing():
    m = TextGenerationMetric("a b c d", "a a")
    assert m.BP() == pytest.approx(exp(-1))
    assert m.LR() == 0.5
    assert m.BLEU() == pytest.approx(exp(-1) / 2)
    assert m.BLEU(smooth="none") == m.BLEU(effective_order=False) == 0
    assert m.BLEU(y_pred="x") == 0
    assert m.BLEU(y_pred="a b c d") == 1
    assert m.BLEU("a", "a") == 1
    assert m.BLEU(["a b", "a"], ["a b", "b"], max_order=1) == pytest.approx(2 / 3)


def test_multiple_references_and_tokenization():
    m = TextGenerationMetric([["a", "b c d"], ["red bird"]], ["a b", "Red   bird"], lowercase=True)
    assert m.BP() == 1
    assert m.LR() == 4 / 3
    assert m.BLEU(max_order=1) == 1
    assert m.EM() == 0.5
    np.testing.assert_array_equal(m.EM(multi_output="raw_values"), [0, 1])
    assert m.ROUGE1() == pytest.approx((2 / 3 + 1) / 2)
    assert m.WER() == 1 / 3
    assert TextGenerationMetric(["a", "b"], ["a", "b"], tokenized=True).D2() == 1
    assert TextGenerationMetric(["a", "b"], ["a", "b"]).D2() == 0
    assert TextGenerationMetric("a", "A").EM() == 0


def test_rouge_and_distinct():
    m = TextGenerationMetric("a b c", "a x b c")
    assert m.ROUGE1() == m.ROUGEL() == pytest.approx(6 / 7)
    assert m.ROUGE2() == m.ROUGEN(n=2) == pytest.approx(2 / 5)
    assert m.ROUGE2(measure="precision") == pytest.approx(1 / 3)
    assert m.ROUGEL(measure="recall") == 1
    assert m.ROUGEL(y_pred="c b a") == pytest.approx(1 / 3)
    assert m.D1(["a a", "b b"]) == 0.5
    assert m.D2(["a a", "a a"]) == 0.5
    assert m.DN(n=5) == 0


def test_chrf_and_edits():
    m = TextGenerationMetric("abc", "ab")
    assert m.CHRF(max_order=1) == pytest.approx(5 * 2 / 3 / (4 + 2 / 3))
    assert m.CHRF(max_order=1, beta=1e180) == pytest.approx(2 / 3)
    assert m.CHRF("ab cd", "abcd") == 1
    assert m.CHRF("ab cd", "abcd", whitespace=True) < 1
    assert m.CHRF([["xx", "ab"]], ["ab"]) == 1
    # Short references omit unavailable orders from the pooled precision denominator.
    assert m.CHRF(["a", "bb"], ["aa", "bb"], max_order=2, beta=1) == pytest.approx(14 / 15)
    assert m.CHRF("abc", "xyz") == 0
    assert m.CER("kitten", "sitting") == 0.5
    assert m.WER(["a b", "x"], ["a", "x y z"]) == 1
    assert m.WER("b", "a b c") == 2


def test_empty_sentences():
    m = TextGenerationMetric("", "")
    assert m.EM() == m.LR() == 1
    assert m.BLEU() == m.CER() == m.WER() == m.BP() == m.CHRF() == 0
    assert m.ROUGE1() == m.ROUGEL() == 0
    assert m.WER(y_pred="one two") == 2
    assert m.LR(y_pred="a") == np.inf


@pytest.mark.parametrize("kwargs", [
    {"y_true": None}, {"y_true": [[]]}, {"y_pred": [1]}, {"y_pred": ["a", "b"]},
    {"y_true": ["a b"], "y_pred": ["a"], "tokenized": True},
])
def test_bad_corpora(kwargs):
    with pytest.raises(ValueError):
        TextGenerationMetric(**{**dict(y_true="a", y_pred="a"), **kwargs}).EM()


def test_bad_options():
    m = TextGenerationMetric("a", "a")
    with pytest.raises(ValueError):
        m.BLEU(smooth="unknown")
    with pytest.raises(ValueError):
        m.ROUGEN(n=-1)
    with pytest.raises(ValueError):
        m.ROUGEL(measure="unknown")
    with pytest.raises(ValueError):
        m.CHRF(beta=0)
