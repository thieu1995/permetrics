RNX - Adjusted Neighborhood Preservation
========================================

Normalize neighborhood overlap so random neighborhoods score zero and identical ones score one.
Use ``adjusted_neighborhood_preservation()`` or ``RNX()``.

.. math::

    R(k)=\frac{(n-1)Q(k)-k}{n-1-k}

The ranks exclude self-pairs. The default neighborhood size is one. Except for
AUC_RNX, pass ``k`` to change it.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.RNX(), 5))  # -0.5

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
