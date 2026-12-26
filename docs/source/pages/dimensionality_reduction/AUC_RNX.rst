AUC_RNX - Area Under RNX Curve
==============================

Average RNX across neighborhood sizes with reciprocal weights to emphasize local structure.
Use ``area_under_rnx_curve()`` or ``AUC_RNX()``.

.. math::

    \frac{\sum_{k=1}^{n-2}R(k)/k}{\sum_{k=1}^{n-2}1/k}

The ranks exclude self-pairs. The default neighborhood size is one. Except for
AUC_RNX, pass ``k`` to change it.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.AUC_RNX(), 5))  # 0.0

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
