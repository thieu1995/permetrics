Recommendation Metrics
======================

Compare ranked item IDs and the fraction of a catalog shown to users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric([["a", "c"], ["b"]], [["a", "b"], ["b", "c"]], catalog=["a", "b", "c", "d"])
    print(metric.P())  # 0.5
    print(metric.CC())  # 0.75

See :doc:`/pages/recommendation` for input options, formulas and examples.
