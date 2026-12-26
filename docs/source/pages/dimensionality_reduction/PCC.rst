PCC - Pearson Correlation Coefficient
=====================================

Compute the Pearson correlation of the two condensed distance vectors.
Use ``pearson_correlation_coefficient()`` or ``PCC()``.

.. math::

    \mathrm{corr}(D,d)

Use the condensed vectors of pairwise distances. Constant vectors have undefined
correlation.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.PCC(), 5))  # 0.81473

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
