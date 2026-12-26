CHRF - Character n-gram F-score
===============================

Corpus character n-gram F-score with beta two and up to six orders by default.
Use ``chrf_score()`` or ``CHRF()``.

.. math::

    \frac{(1+\beta^2)\bar P\bar R}{\beta^2\bar P+\bar R}

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.CHRF(), 5))  # 0.57757

See :doc:`../text_generation` for notation, input formats and edge cases.
