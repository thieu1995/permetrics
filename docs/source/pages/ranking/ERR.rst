ERR - Expected Reciprocal Rank
==============================

Estimate the reciprocal rank where a user stops searching.
Use ``expected_reciprocal_rank()`` or ``ERR()``.

.. math::

    s_i = \frac{2^{y_i}-1}{2^G},\qquad
    ERR@k = \sum_{i=1}^{k}\frac{s_i}{i}\prod_{j<i}(1-s_j)

A user reaches rank i only after skipping every earlier item. The stop
probability :math:`s_i` depends on the grade :math:`y_i` and the maximum
possible grade G :cite:`chapelle2009err`. By default G is the largest grade in
the entire batch. Specify the same ``max_grade`` across batches for comparable
scores. Score ties retain input order. Zero grades throughout yield zero.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([2, 1], [0.9, 0.1])
    print(round(metric.ERR(max_grade=2), 4))  # 0.7812

See :doc:`../ranking` for input formats and query aggregation.
