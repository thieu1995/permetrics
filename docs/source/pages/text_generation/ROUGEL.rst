ROUGEL - ROUGE-L
================

Mean best-reference F1 based on the longest common token subsequence.
Use ``rouge_l()`` or ``ROUGEL()``.

.. math::

    \frac{2\,LCS(h,r)}{|h|+|r|}

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.ROUGEL(), 5))  # 0.83333

See :doc:`../text_generation` for notation, input formats and edge cases.
