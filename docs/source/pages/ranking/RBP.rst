RBP - Rank-Biased Precision
===========================

Model a user who continues to the next result with probability p.
Use ``rank_biased_precision()`` or ``RBP()``.

.. math::

    RBP@k = (1-p)\sum_{i=1}^{k} h_i\,p^{i-1}

The persistence parameter ``p`` defaults to 0.8 and lies in [0, 1).
A hit at rank i has indicator :math:`h_i=1`. At p equal to zero only rank 1
matters. The unseen tail receives no credit, so even k perfect results
give :math:`1-p^k` :cite:`moffat2008rbp`.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 1, 0, 0], [3, 5, 4, 2, 1])
    print(round(metric.RBP(k=3, p=0.5), 4))  # 0.375

See :doc:`../ranking` for input formats and query aggregation.
