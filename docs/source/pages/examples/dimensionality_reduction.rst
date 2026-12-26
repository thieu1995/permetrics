Dimensionality Reduction Metrics
================================

Compare matching rows of original and embedded coordinates. Doubling every distance preserves the neighbors and changes the distance scale.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0]], [[0], [2], [6]])
    print(metric.TW(k=1))  # 1.0
    print(metric.NS())  # 1.0

See :doc:`/pages/dimensionality_reduction` for input options, formulas and examples.
