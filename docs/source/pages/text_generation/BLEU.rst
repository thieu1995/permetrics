BLEU - Corpus BLEU
==================

Corpus BLEU with clipped n-gram precision, exponential smoothing and effective order by default.
Use ``bleu_score()`` or ``BLEU()``.

.. math::

    BP\exp\left(\frac1N\sum_{n=1}^N\log p_n\right)

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.BLEU(), 5))  # 0.59282

See :doc:`../text_generation` for notation, input formats and edge cases.
