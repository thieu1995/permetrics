IAP - Eleven-point Interpolated Average Precision
=================================================

Summarize the interpolated precision curve on the classic eleven-point recall grid.
Use ``eleven_point_average_precision()`` or ``IAP()``.

.. math::

    IAP = \frac{1}{11}\sum_{j=0}^{10}P_{\mathrm{interp}}(j/10)

For each recall level from 0 to 1 in steps of 0.1, compute :doc:`IP`.
Unreached recall levels contribute zero. A query without relevant items
uses the configured fallback. See :cite:`manning2008ir`.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 0, 1], [4, 3, 2, 1])
    print(round(metric.IAP(), 4))  # 0.7727

See :doc:`../ranking` for input formats and query aggregation.
