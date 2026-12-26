CER - Character error rate
==========================

Total character edit distance divided by total reference characters, including normalized spaces.
Use ``character_error_rate()`` or ``CER()``.

.. math::

    \frac{\sum_i d_{\mathrm{char}}(h_i,r_i)}{\sum_i|r_i|_{\mathrm{char}}}

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.CER(), 5))  # 0.2381

See :doc:`../text_generation` for notation, input formats and edge cases.
