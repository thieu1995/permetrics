MAP - Mean Average Precision
============================

Reward early hits throughout a ranked result list.
Use ``mean_average_precision()`` or ``MAP()``.

.. math::

    AP_q@k = \frac{\sum_{i=1}^{k} h_{qi}\,P_q@i}{D_q},\qquad
    MAP@k = \frac{1}{Q}\sum_{q=1}^{Q} AP_q@k

Each hit contributes the precision at its rank :cite:`manning2008ir`.
The default ``denominator="total"`` uses the full relevant count R, as in
`trec_eval <https://github.com/usnistgov/trec_eval/blob/main/m_map_cut.c>`_.
With ``denominator="min"``, D is the smaller of R and k, as in
`RecBole <https://recbole.io/docs/recbole/recbole.evaluator.metrics.html>`_.
Without k the second convention uses the length of the returned list as k.
For per-query AP use ``multi_output="raw_values"``. No relevant items means
undefined AP. With relevant items but no hits AP is zero.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 0, 1, 1], [4, 3, 2, 1])
    print(round(metric.MAP(k=1), 4))  # 0.3333
    print(metric.MAP(k=1, denominator="min"))  # 1.0

See :doc:`../ranking` for input formats and query aggregation.
