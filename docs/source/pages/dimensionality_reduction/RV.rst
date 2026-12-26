RV - Residual Variance
======================

Measure the distance variance left unexplained by a linear fit.
Use ``residual_variance()`` or ``RV()``.

.. math::

    1-\mathrm{corr}(D,d)^2

Use the condensed vectors of pairwise distances. Constant vectors have undefined
correlation.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.RV(), 5))  # 0.33622

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
