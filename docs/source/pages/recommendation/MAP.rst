MAP - Mean average precision
============================

Average precision at hits, normalized by all relevant items by default.
Use ``mean_average_precision()`` or ``MAP()``.

.. math::

    \frac{\sum_{j\le k}P_u(j)\mathbf{1}\{L_{uj}\in T_u\}}{|T_u|}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.MAP(), 5))  # 0.75

See :doc:`../recommendation` for notation, input formats and edge cases.
