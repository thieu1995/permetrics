KTAU - Kendall Tau-b
====================

Compare distance orderings with Kendall tau-b, correcting for ties in either vector.
Use ``kendall_tau()`` or ``KTAU()``.

.. math::

    \frac{C-D'}{\sqrt{(C+D'+T_X)(C+D'+T_Y)}}

Use the condensed vectors of pairwise distances. Constant vectors have undefined
correlation.

.. code-block:: python

    from permetrics import DimensionalityReductionMetric

    metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0], [7, 0]], [[0], [2], [1], [6]])
    print(round(metric.KTAU(), 5))  # 0.55205

See :doc:`../dimensionality_reduction` for notation, input formats and edge cases.
