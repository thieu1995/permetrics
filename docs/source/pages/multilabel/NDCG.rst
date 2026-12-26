NDCG - Normalized Discounted Cumulative Gain
============================================

Reward relevant labels displayed near the top.
Use ``normalized_discounted_cumulative_gain()`` or ``NDCG()``.

.. math::

    NDCG_i@k = \frac{\sum_{j=1}^{k}g_j/\log_2(j+1)}
    {\sum_{j=1}^{\min(k,|Y_i|)}1/\log_2(j+1)}

Each gain g is binary relevance in score order. Equal scores share their
mean gain before truncation. An empty target scores zero. The default k
is 1. See :cite:`jarvelin2002gain,mcsherry2008ties` and :doc:`../ranking/NDCG`.

.. code-block:: python

    from permetrics import MultiLabelMetric

    metric = MultiLabelMetric([[1, 0, 1]], [[0.9, 0.6, 0.3]])
    print(round(metric.NDCG(k=3), 4))  # 0.9197

See :doc:`../multilabel` for input formats, averaging and sample weights.
