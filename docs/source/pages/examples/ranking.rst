Ranking Metrics
===============

For a single query, provide one vector of grades and one vector of scores.
Multiple rows represent separate queries. The mean gives each query the
same weight, even if one has more candidates.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([[1, 0, 1], [0, 1]], [[0.9, 0.6, 0.2], [0.8, 0.4]])
    print(metric.MRR())  # 0.75
    print(metric.get_metrics_by_dict({"P": {"k": 1}, "R": {"k": 2}}))  # {'P': 0.5, 'R': 0.75}
    print(RankingMetric().recall_at_k([1, 0, 1], [0.9, 0.6, 0.2], k=2))  # 0.5

If a search service already returns a list in rank order, pass item IDs.

.. code-block:: python

    from permetrics import RankingMetric

    search = RankingMetric(["a", "b"], ["other", "a"], input_format="items")
    print(search.MRR())  # 0.5
    print(search.MAP())  # 0.25

See :doc:`/pages/ranking` for graded judgments, query weights and tie conventions.
