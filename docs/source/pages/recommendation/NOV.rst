NOV - Novelty
=============

Mean self-information in bits based on historical interaction frequencies.
Use ``novelty()`` or ``NOV()``.

.. math::

    -\frac1{|L_u|}\sum_{i\in L_u}\log_2(f_i/\sum_j f_j)

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.NOV(), 5))  # 1.75

See :doc:`../recommendation` for notation, input formats and edge cases.
