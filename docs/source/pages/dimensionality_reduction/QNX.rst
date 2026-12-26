QNX - Neighborhood Preservation
===============================

Measure the fraction of original k-nearest neighbors retained per observation.
Use ``neighborhood_preservation()`` or ``QNX()``.

.. math::

    Q(k)=\frac{1}{nk}\sum_i |N_i^X(k)\cap N_i^Y(k)|

The ranks exclude self-pairs. The default neighborhood size is one. Except for
AUC_RNX, pass ``k`` to change it.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.QNX(), 5))  # 0.0

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
