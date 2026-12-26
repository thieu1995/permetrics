EM - Exact match
================

Fraction of predictions matching any reference token sequence.
Use ``exact_match()`` or ``EM()``.

.. math::

    \frac1m\sum_i I(h_i\in R_i)

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.EM(), 5))  # 0.5

See :doc:`../text_generation` for notation, input formats and edge cases.
