WER - Word error rate
=====================

Total word edit distance divided by total reference words.
Use ``word_error_rate()`` or ``WER()``.

.. math::

    \frac{\sum_i d_{\mathrm{word}}(h_i,r_i)}{\sum_i|r_i|_{\mathrm{word}}}

Score two generated sentences with alternative references for the first sentence.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric(
        [["a red bird", "one red bird"], ["a blue fish"]],
        ["a red bird", "a small fish"],
    )
    print(round(metric.WER(), 5))  # 0.16667

See :doc:`../text_generation` for notation, input formats and edge cases.
