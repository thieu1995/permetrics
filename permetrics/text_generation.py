"""Token and character metrics for generated text."""

import numpy as np

from permetrics.evaluator import Evaluator
from permetrics.utils import text_generation_util as tg
from permetrics.utils.data_util import reduce_rows


class TextGenerationMetric(Evaluator):
    """Compare a hypothesis or batch to one or more references per example.

    Args:
        y_true: Reference string, list of strings, or nested alternatives per example.
        y_pred: Generated string or list of strings.
        lowercase: Apply Unicode lowercasing before comparison.
        tokenized: Treat each sentence as a sequence of tokens instead of a string.
    """

    SUPPORT = {
        "BLEU": {"type": "max", "range": "[0, 1]", "best": "1"},
        "BP": {"type": "unknown", "range": "[0, 1]", "best": "unknown"},
        "ROUGE1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ROUGE2": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ROUGEN": {"type": "max", "range": "[0, 1]", "best": "1"},
        "ROUGEL": {"type": "max", "range": "[0, 1]", "best": "1"},
        "CHRF": {"type": "max", "range": "[0, 1]", "best": "1"},
        "WER": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "CER": {"type": "min", "range": "[0, +inf)", "best": "0"},
        "EM": {"type": "max", "range": "[0, 1]", "best": "1"},
        "D1": {"type": "max", "range": "[0, 1]", "best": "1"},
        "D2": {"type": "max", "range": "[0, 1]", "best": "1"},
        "DN": {"type": "max", "range": "[0, 1]", "best": "1"},
        "LR": {"type": "unknown", "range": "[0, +inf)", "best": "1"},
    }

    def __init__(self, y_true=None, y_pred=None, *, lowercase=False, tokenized=False):
        super().__init__(y_true, y_pred)
        self.lowercase = lowercase
        self.tokenized = tokenized

    def _predictions(self, y_pred):
        return tg.corpus(self.y_pred if y_pred is None else y_pred, self.tokenized, self.lowercase)

    def get_processed_data(self, y_true=None, y_pred=None):
        """Return tokenized alternative references and aligned hypotheses."""
        refs = tg.corpus(self.y_true if y_true is None else y_true, self.tokenized, self.lowercase, references=True)
        predictions = self._predictions(y_pred)
        if len(refs) != len(predictions):
            raise ValueError("Provide the same number of reference groups and hypotheses.")
        return refs, predictions

    def _rouge(self, y_true, y_pred, n, measure, multi_output):
        refs, predictions = self.get_processed_data(y_true, y_pred)
        scores = [max(tg.rouge(row, hyp, n, measure) for row in rows) for rows, hyp in zip(refs, predictions)]
        return reduce_rows(scores, multi_output)

    def bleu_score(self, y_true=None, y_pred=None, *, max_order=4, smooth="exp", effective_order=True):
        """Corpus BLEU with clipped n-gram precision, exponential smoothing and effective order by default."""
        return tg.bleu(*self.get_processed_data(y_true, y_pred), max_order, smooth, effective_order)

    def brevity_penalty(self, y_true=None, y_pred=None):
        """BLEU length penalty using the closest reference length per prediction."""
        return tg.penalty(*tg.lengths(*self.get_processed_data(y_true, y_pred)))

    def rouge_1(self, y_true=None, y_pred=None, *, measure="f1", multi_output="uniform_average"):
        """Mean best-reference unigram overlap F1."""
        return self._rouge(y_true, y_pred, 1, measure, multi_output)

    def rouge_2(self, y_true=None, y_pred=None, *, measure="f1", multi_output="uniform_average"):
        """Mean best-reference bigram overlap F1."""
        return self._rouge(y_true, y_pred, 2, measure, multi_output)

    def rouge_n(self, y_true=None, y_pred=None, *, n=1, measure="f1", multi_output="uniform_average"):
        """Mean best-reference n-gram overlap, defaulting to unigram F1."""
        tg.check_order(n)
        return self._rouge(y_true, y_pred, n, measure, multi_output)

    def rouge_l(self, y_true=None, y_pred=None, *, measure="f1", multi_output="uniform_average"):
        """Mean best-reference F1 based on the longest common token subsequence."""
        return self._rouge(y_true, y_pred, None, measure, multi_output)

    def chrf_score(self, y_true=None, y_pred=None, *, max_order=6, beta=2.0, whitespace=False):
        """Corpus character n-gram F-score with beta two and up to six orders by default."""
        return tg.chrf(*self.get_processed_data(y_true, y_pred), max_order, beta, whitespace)

    def word_error_rate(self, y_true=None, y_pred=None):
        """Total word edit distance divided by total reference words."""
        return tg.error_rate(*self.get_processed_data(y_true, y_pred), character=False)

    def character_error_rate(self, y_true=None, y_pred=None):
        """Total character edit distance divided by total reference characters, including normalized spaces."""
        return tg.error_rate(*self.get_processed_data(y_true, y_pred), character=True)

    def exact_match(self, y_true=None, y_pred=None, *, multi_output="uniform_average"):
        """Fraction of predictions matching any reference token sequence."""
        refs, predictions = self.get_processed_data(y_true, y_pred)
        return reduce_rows([hyp in rows for rows, hyp in zip(refs, predictions)], multi_output)

    def distinct_1(self, y_pred=None):
        """Fraction of distinct unigrams in the generated corpus."""
        return self.distinct_n(y_pred, n=1)

    def distinct_2(self, y_pred=None):
        """Fraction of distinct bigrams without crossing sentence boundaries."""
        return self.distinct_n(y_pred, n=2)

    def distinct_n(self, y_pred=None, *, n=1):
        """Number of unique generated n-grams divided by their total count."""
        tg.check_order(n)
        counts = 0
        seen = set()
        for hyp in self._predictions(y_pred):
            grams = tg.ngrams(hyp, n)
            counts += sum(grams.values())
            seen.update(grams)
        return len(seen) / counts if counts else 0.0

    def length_ratio(self, y_true=None, y_pred=None):
        """Ratio of generated token count to the total closest-reference length."""
        c, r = tg.lengths(*self.get_processed_data(y_true, y_pred))
        return c / r if r else (np.inf if c else 1.0)

    BLEU = bleu_score
    BP = brevity_penalty
    ROUGE1 = ROUGE_1 = rouge_1
    ROUGE2 = ROUGE_2 = rouge_2
    ROUGEN = ROUGE_N = rouge_n
    ROUGEL = ROUGE_L = rouge_l
    CHRF = chrF = chrf_score
    WER = word_error_rate
    CER = character_error_rate
    EM = exact_match
    D1 = distinct_1
    D2 = distinct_2
    DN = distinct_n
    LR = length_ratio
