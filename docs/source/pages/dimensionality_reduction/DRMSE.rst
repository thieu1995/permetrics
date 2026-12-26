DRMSE - Distance Root Mean Squared Error
========================================

Use the root mean squared distance change to emphasize large distortions.
Use ``distance_root_mean_squared_error()`` or ``DRMSE()``.

.. math::

    \sqrt{\frac{1}{M}\sum_{i<j}(D_{ij}-d_{ij})^2}

The units of D and d should agree. Each pair of samples contributes once.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.DRMSE(), 5))  # 1.41421

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
