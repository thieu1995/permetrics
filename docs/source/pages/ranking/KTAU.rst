KTAU - Kendall’s Tau-b
======================

Compare two orderings while accounting for ties in either one.
Use ``kendall_tau()`` or ``KTAU()``.

.. math::

    \tau_b = \frac{C-D}{\sqrt{(C+D+T_y)(C+D+T_s)}}

C and D count concordant and discordant pairs. The T terms count pairs tied
only on grade or only on score. A constant sequence makes tau-b undefined.
A complete reversal of distinct grades gives -1. See `SciPy kendalltau <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html>`_.

.. code-block:: python

    from permetrics import RankingMetric

    metric = RankingMetric([1, 2, 3], [3, 2, 1])
    print(round(metric.KTAU(), 4))  # -1.0

See :doc:`../ranking` for input formats and query aggregation.
