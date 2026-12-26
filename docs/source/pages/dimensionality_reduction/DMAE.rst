DMAE - Distance Mean Absolute Error
===================================

Measure the mean absolute distance change across all unordered pairs.
Use ``distance_mean_absolute_error()`` or ``DMAE()``.

.. math::

    \frac{1}{M}\sum_{i<j}|D_{ij}-d_{ij}|

The units of D and d should agree. Each pair of samples contributes once.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.DMAE(), 5))  # 1.33333

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
