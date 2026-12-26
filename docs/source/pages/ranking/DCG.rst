DCG - Discounted Cumulative Gain
================================

Give more weight to gains near the top of the list.
Use ``discounted_cumulative_gain()`` or ``DCG()``.

.. math::

    DCG@k = \sum_{i=1}^{k} \frac{g_i}{\log_2(i+1)}

The first result receives its full gain :cite:`jarvelin2002gain`.
The default uses the original grades and averages tied gains before truncation,
following `scikit-learn <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.dcg_score.html>`_.
Use ``gain="exponential"`` for :math:`2^y-1` or ``ignore_ties=True`` to
preserve input order within ties.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([3, 0, 1], [1, 2, 0])
    print(round(metric.DCG(k=2), 4))  # 1.8928

See :doc:`../ranking` for input formats and query aggregation.
