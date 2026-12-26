P - Precision at k
==================

Share of recommendation slots occupied by held-out relevant items.
Use ``precision_at_k()`` or ``P()``.

.. math::

    \frac{|L_u\cap T_u|}{k}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.P(), 5))  # 0.5

See :doc:`../recommendation` for notation, input formats and edge cases.
