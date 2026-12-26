ROUGE1 - ROUGE-1
================

Mean best-reference unigram overlap F1.
Use ``rouge_1()`` or ``ROUGE1()``.

.. math::

    F_1(P_1,R_1)

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.ROUGE1(), 5))  # 0.83333

See :doc:`../text_generation` for notation, input formats and edge cases.
