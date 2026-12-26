CG - Cumulative Gain
====================

Measure the total value of the first k results.
Use ``cumulative_gain()`` or ``CG()``.

.. math::

    CG@k = \sum_{i=1}^{k}g_i

The default gain g is the relevance grade y. Set ``gain="exponential"``
for :math:`2^y-1`. By default, tied items share the mean gain of their block
even across the cutoff. See :doc:`DCG` for position discounts and
:cite:`jarvelin2002gain` for cumulative gain.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([3, 0, 1], [1, 2, 0])
    print(round(metric.CG(k=2), 4))  # 3.0

See :doc:`../ranking` for input formats and query aggregation.
