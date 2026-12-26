ROUGE2 - ROUGE-2
================

Mean best-reference bigram overlap F1.
Use ``rouge_2()`` or ``ROUGE2()``.

.. math::

    F_1(P_2,R_2)

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.ROUGE2(), 5))  # 0.5

See :doc:`../text_generation` for notation, input formats and edge cases.
