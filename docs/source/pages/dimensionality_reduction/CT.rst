CT - Continuity
===============

Penalize original neighbors lost in the embedding according to their new ranks.
Use ``continuity()`` or ``CT()``.

.. math::

    1-\frac{2\sum_{r_{ij}\le k}(s_{ij}-k)_+}{nk(2n-3k-1)}

The ranks exclude self-pairs. The default neighborhood size is one. Except for
AUC_RNX, pass ``k`` to change it.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.CT(), 5))  # 0.5

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
