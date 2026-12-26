IP - Interpolated Precision
===========================

Find the best precision achieved once a specified recall level has been reached.
Use ``interpolated_precision()`` or ``IP()``.

.. math::

    P_{\mathrm{interp}}(r) = \max_{i\le k\,:\,R@i\ge r} P@i

Set ``recall_level`` between zero and one (default 0.5). The score is zero
if the target recall is unreachable, and undefined if no relevant item exists.
See :cite:`manning2008ir` and :doc:`IAP`.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 1, 0, 0], [3, 5, 4, 2, 1])
    print(round(metric.IP(recall_level=0.5), 4))  # 0.6667

See :doc:`../ranking` for input formats and query aggregation.
