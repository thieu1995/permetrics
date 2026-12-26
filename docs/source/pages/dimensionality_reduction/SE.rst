SE - Sammon Error
=================

Weight short original distances more heavily and omit zero-distance pairs.
Use ``sammon_error()`` or ``SE()``.

.. math::

    \frac{1}{\sum_{i<j}D_{ij}}\sum_{i<j:D_{ij}>0}\frac{(D_{ij}-d_{ij})^2}{D_{ij}}

The units of D and d should agree. Each pair of samples contributes once.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.SE(), 5))  # 0.16925

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
