CC - Catalog coverage
=====================

Share of catalog items reaching at least one user.
Use ``catalog_coverage()`` or ``CC()``.

.. math::

    \frac{|\bigcup_u L_u|}{|C|}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.CC(), 5))  # 0.75

See :doc:`../recommendation` for notation, input formats and edge cases.
