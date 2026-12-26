BP - Brevity penalty
====================

BLEU length penalty using the closest reference length per prediction.
Use ``brevity_penalty()`` or ``BP()``.

.. math::

    \exp(\min(0,1-r/c))

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.BP(), 5))  # 1.0

See :doc:`../text_generation` for notation, input formats and edge cases.
