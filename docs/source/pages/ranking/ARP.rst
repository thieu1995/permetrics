ARP - Average Relevance Position
================================

Measure the typical position of a relevant item. Lower is better.
Use ``average_relevance_position()`` or ``ARP()``.

.. math::

    ARP = \frac{\sum_i y_i\,r_i}{\sum_i y_i}

Each grade y weights the item's one-based rank r. Equal scores share their
average rank. All-zero grades give an undefined result. The evaluator averages
query scores equally by default. See `TensorFlow Ranking <https://www.tensorflow.org/ranking/api_docs/python/tfr/keras/metrics/ARPMetric>`_
for the per-list definition.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 1, 0, 0], [3, 5, 4, 2, 1])
    print(round(metric.ARP(), 4))  # 2.5

See :doc:`../ranking` for input formats and query aggregation.
