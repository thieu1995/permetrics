SCC - Spearman Correlation Coefficient
======================================

Compare pairwise distance ranks, assigning average ranks to tied distances.
Use ``spearman_correlation_coefficient()`` or ``SCC()``.

.. math::

    \mathrm{corr}(\mathrm{rank}(D),\mathrm{rank}(d))

Use the condensed vectors of pairwise distances. Constant vectors have undefined
correlation.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.SCC(), 5))  # 0.7537

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
