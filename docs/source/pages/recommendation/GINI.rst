GINI - Exposure Gini index
==========================

Measure exposure inequality including catalog items with no exposure.
Use ``gini_index()`` or ``GINI()``.

.. math::

    \frac{\sum_{i=1}^{m}(2i-m-1)c_{(i)}}{m\sum_i c_i}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.GINI(), 5))  # 0.375

See :doc:`../recommendation` for notation, input formats and edge cases.
