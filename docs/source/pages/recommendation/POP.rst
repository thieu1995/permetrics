POP - Average popularity
========================

Average historical interaction count of the recommended items.
Use ``average_popularity()`` or ``POP()``.

.. math::

    \frac1{|L_u|}\sum_{i\in L_u}f_i

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.POP(), 5))  # 1.25

See :doc:`../recommendation` for notation, input formats and edge cases.
