ROUGEN - ROUGE-N
================

Mean best-reference n-gram overlap, defaulting to unigram F1.
Use ``rouge_n()`` or ``ROUGEN()``.

.. math::

    F_1(P_n,R_n)=\frac{2\sum_g\min(H_g,R_g)}{\sum_g(H_g+R_g)}

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.ROUGEN(), 5))  # 0.83333

See :doc:`../text_generation` for notation, input formats and edge cases.
