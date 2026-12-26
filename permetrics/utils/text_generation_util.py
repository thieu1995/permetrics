"""Token alignment, n-gram counts and linear-space sequence comparisons."""

from collections import Counter
from math import exp, log

import numpy as np


def _sequence(value):
    return isinstance(value, (tuple, list)) or (isinstance(value, np.ndarray) and value.ndim > 0)


def _sentence(value, tokenized):
    if not tokenized:
        return isinstance(value, str)
    return _sequence(value) and all(isinstance(t, str) and t and not any(c.isspace() for c in t) for t in value)


def corpus(values, tokenized, lowercase, references=False):
    """Normalize strings or token sequences, retaining alternative references per row."""
    if _sentence(values, tokenized):
        values = [values]
    if not _sequence(values) or not len(values):
        raise ValueError("Provide a sentence or a nonempty corpus.")

    def tokens(row):
        if not _sentence(row, tokenized):
            raise ValueError("Use strings, or lists of nonempty tokens with tokenized=True.")
        words = row if tokenized else row.split()
        return tuple(t.lower() if lowercase else t for t in words)

    if not references:
        return [tokens(row) for row in values]
    result = []
    for row in values:
        if _sentence(row, tokenized):
            row = [row]
        if not _sequence(row) or not len(row):
            raise ValueError("Each hypothesis requires at least one reference.")
        result.append([tokens(ref) for ref in row])
    return result


def check_order(n):
    """Validate n-gram order before building count tables."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("The n-gram order must be a positive integer.")


def ngrams(words, n):
    """Count overlapping n-grams within one sequence."""
    return Counter(words[i:i + n] for i in range(len(words) - n + 1))


def lengths(refs, hypotheses):
    """Choose closest reference length per hypothesis, preferring shorter ties."""
    c = sum(map(len, hypotheses))
    r = sum(min(map(len, rows), key=lambda length: (abs(length - len(hyp)), length)) for rows, hyp in zip(refs, hypotheses))
    return c, r


def penalty(c, r):
    """Compute BLEU brevity penalty, including the empty-corpus case."""
    return exp(min(0, 1 - r / c)) if c else 0.0


def bleu(refs, hypotheses, max_order, smooth, effective_order):
    """Pool clipped token counts and apply optional exponential smoothing."""
    check_order(max_order)
    if smooth not in ("none", "exp"):
        raise ValueError("smooth must be 'none' or 'exp'.")
    logs, factor = [], 1.0
    for n in range(1, max_order + 1):
        hits = total = 0
        for rows, hyp in zip(refs, hypotheses):
            predicted = ngrams(hyp, n)
            maximum = Counter()
            for row in rows:
                maximum |= ngrams(row, n)
            hits += sum((predicted & maximum).values())
            total += sum(predicted.values())
        if total == 0 and effective_order:
            break
        if not total or (not hits and (smooth == "none" or n == 1)):
            return 0.0
        if hits:
            logs.append(log(hits / total))
        else:
            factor *= 2
            logs.append(log(1 / (factor * total)))
    return penalty(*lengths(refs, hypotheses)) * exp(sum(logs) / len(logs)) if logs else 0.0


def sequence_distance(a, b, lcs=False):
    """Compute LCS length or Levenshtein distance with one row of working storage."""
    if len(a) < len(b):
        a, b = b, a
    row = [0] * (len(b) + 1) if lcs else list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], 0 if lcs else i
        for j, y in enumerate(b, 1):
            above = row[j]
            if lcs:
                row[j] = previous + 1 if x == y else max(row[j - 1], above)
            else:
                row[j] = min(row[j - 1] + 1, above + 1, previous + (x != y))
            previous = above
    return row[-1]


def rouge(ref, hyp, n, measure):
    """Score one reference using a clipped overlap or the LCS."""
    if n is None:
        hits, a, b = sequence_distance(ref, hyp, lcs=True), len(ref), len(hyp)
    else:
        check_order(n)
        x, y = ngrams(ref, n), ngrams(hyp, n)
        hits, a, b = sum((x & y).values()), sum(x.values()), sum(y.values())
    if measure == "precision":
        return hits / b if b else 0.0
    if measure == "recall":
        return hits / a if a else 0.0
    if measure != "f1":
        raise ValueError("measure must be 'precision', 'recall' or 'f1'.")
    return 2 * hits / (a + b) if a + b else 0.0


def error_rate(refs, hypotheses, character):
    """Minimize raw edits per example, then aggregate over selected reference lengths."""
    errors = size = 0
    for rows, hyp in zip(refs, hypotheses):
        if character:
            hyp = " ".join(hyp)
            rows = [" ".join(row) for row in rows]
        edits, length = min((sequence_distance(row, hyp), len(row)) for row in rows)
        errors += edits
        size += length
    return errors / size if size else float(errors)


def _chrf(counts, beta):
    present = counts[(counts[:, 0] > 0) & (counts[:, 1] > 0)]
    if not len(present):
        return 0.0
    precision, recall = (present[:, 2, None] / present[:, :2]).mean(axis=0)
    a, b = (1.0, beta ** 2) if beta <= 1 else ((1 / beta) ** 2, 1.0)
    denom = b * precision + a * recall
    return float((a + b) * precision * recall / denom) if denom else 0.0


def chrf(refs, hypotheses, max_order, beta, whitespace):
    """Pool chrF counts after selecting the best-scoring reference per hypothesis."""
    check_order(max_order)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite.")
    join = " " if whitespace else ""

    def tables(row):
        text = join.join(row)
        return [ngrams(text, n) for n in range(1, max_order + 1)]

    counts = np.zeros((max_order, 3))
    for rows, hyp in zip(refs, hypotheses):
        predicted = tables(hyp)
        # As in SacreBLEU, skip hypothesis counts for orders unavailable in this reference.
        options = (np.array([(sum(p.values()) if r else 0, sum(r.values()), sum((p & r).values())) for p, r in zip(predicted, tables(row))]) for row in rows)
        counts += max(options, key=lambda a: _chrf(a, beta))
    return _chrf(counts, beta)
