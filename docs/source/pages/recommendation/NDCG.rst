NDCG - Normalized discounted cumulative gain
============================================

Discount hits by rank and compare with the best possible order.
Use ``normalized_discounted_cumulative_gain()`` or ``NDCG()``.

.. math::

    \frac{\sum_{j\le k}\mathbf{1}\{L_{uj}\in T_u\}/\log_2(j+1)}{\mathrm{IDCG}_u(k)}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.NDCG(), 5))  # 0.80657

See :doc:`../recommendation` for notation, input formats and edge cases.
