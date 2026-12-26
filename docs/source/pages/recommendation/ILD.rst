ILD - Intra list diversity
==========================

Mean pairwise cosine distance between supplied item attribute vectors.
Use ``intra_list_diversity()`` or ``ILD()``.

.. math::

    \left\langle1-\cos(v_i,v_j)\right\rangle_{i<j\in L_u}

Relevance, list diversity and catalog coverage for two users.

.. code-block:: python

    from permetrics import RecommendationMetric

    metric = RecommendationMetric(
        [["a", "c"], ["b"]], [["a", "b"], ["b", "c"]],
        catalog=["a", "b", "c", "d"], popularity={"a": 2, "b": 1, "c": 1},
        item_features={"a": [1, 0], "b": [0, 1], "c": [0, 1]},
        baseline=[["b"], ["a", "c"]],
    )
    print(round(metric.ILD(), 5))  # 0.5

See :doc:`../recommendation` for notation, input formats and edge cases.
