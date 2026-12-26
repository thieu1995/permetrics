PER - Personalization
=====================

Mean Jaccard distance between recommendation lists of distinct users.
Use ``personalization()`` or ``PER()``.

.. math::

    \left\langle1-\frac{|L_u\cap L_v|}{|L_u\cup L_v|}\right\rangle_{u<v}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.PER(), 5))  # 0.66667

See :doc:`../recommendation` for notation, input formats and edge cases.
