P - Precision at k
==================

How many positions in the first k results contain relevant items?
Use ``precision_at_k()`` or ``P()``.

.. math::

    P@k = \frac{1}{k}\sum_{i=1}^{k} h_i

The indicator h is 1 for a relevant item and 0 otherwise. Positions past the
end of a short list count as misses. With no cutoff the denominator is the
number returned. Empty results give zero. See :cite:`manning2008ir`.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 1, 0, 0], [3, 5, 4, 2, 1])
    print(round(metric.P(k=2), 4))  # 0.5

See :doc:`../ranking` for input formats and query aggregation.
