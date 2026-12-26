MRR - Mean reciprocal rank
==========================

Reciprocal rank of the first hit, with zero for no hit.
Use ``mean_reciprocal_rank()`` or ``MRR()``.

.. math::

    1/\min\{j:L_{uj}\in T_u\}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.MRR(), 5))  # 1.0

See :doc:`../recommendation` for notation, input formats and edge cases.
