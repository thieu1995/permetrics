LR - Length ratio
=================

Ratio of generated token count to the total closest-reference length.
Use ``length_ratio()`` or ``LR()``.

.. math::

    c/r

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.LR(), 5))  # 1.0

See :doc:`../text_generation` for notation, input formats and edge cases.
