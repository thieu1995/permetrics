DN - Distinct-n
===============

Number of unique generated n-grams divided by their total count.
Use ``distinct_n()`` or ``DN()``.

.. math::

    |\{g:g\in H_n\}|/|H_n|

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.DN(), 5))  # 0.83333

See :doc:`../text_generation` for notation, input formats and edge cases.
