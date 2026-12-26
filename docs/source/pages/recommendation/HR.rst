HR - Hit rate at k
==================

Fraction of users receiving at least one relevant recommendation.
Use ``hit_rate_at_k()`` or ``HR()``.

.. math::

    \mathbf{1}\{|L_u\cap T_u|>0\}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.HR(), 5))  # 1.0

See :doc:`../recommendation` for notation, input formats and edge cases.
