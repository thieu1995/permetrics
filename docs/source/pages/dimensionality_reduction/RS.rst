RS - Raw Stress
===============

Sum squared changes in pairwise distances, counting each unordered pair once.
Use ``raw_stress()`` or ``RS()``.

.. math::

    \sum_{i<j}(D_{ij}-d_{ij})^2

The units of D and d should agree. Each pair of samples contributes once.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.RS(), 5))  # 12.0

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
