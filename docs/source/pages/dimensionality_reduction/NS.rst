NS - Normalized Stress
======================

Normalize the distance residual norm by the original distance norm.
Use ``normalized_stress()`` or ``NS()``.

.. math::

    \sqrt{\frac{\sum_{i<j}(D_{ij}-d_{ij})^2}{\sum_{i<j}D_{ij}^2}}

The units of D and d should agree. Each pair of samples contributes once.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.NS(), 5))  # 0.32303

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
