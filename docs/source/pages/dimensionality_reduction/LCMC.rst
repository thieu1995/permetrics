LCMC - Local Continuity Meta Criterion
======================================

Subtract the expected overlap of two random neighborhoods from QNX.
Use ``local_continuity_meta_criterion()`` or ``LCMC()``.

.. math::

    Q(k)-k/(n-1)

For fixed k the largest possible value is :math:`1-k/(n-1)`. The
correction grows with neighborhood size. At k = n-1, all samples share
the same complete neighborhood in the two spaces and LCMC is zero.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.LCMC(), 5))  # -0.33333

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
