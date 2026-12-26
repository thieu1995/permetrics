Text Generation Metrics
=======================

Compare whitespace tokens with one substitution.

.. code-block:: python

    from permetrics import TextGenerationMetric

    metric = TextGenerationMetric("one red bird", "one blue bird")
    print(round(metric.WER(), 3))  # 0.333
    print(round(metric.ROUGE1(), 3))  # 0.667

See :doc:`/pages/text_generation` for input options, formulas and examples.
