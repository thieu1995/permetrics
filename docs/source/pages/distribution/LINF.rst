LINF - Chebyshev Distance
=========================

Largest absolute difference in any one bin.
Use ``chebyshev_distance()`` or ``LINF()``.

.. math::

    \max_i |p_i-q_i|

Each bin contributes according to its mass. The positions of the bins do not affect
this score.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.LINF(), 5))  # 0.25

See :doc:`../distribution` for notation, input formats and edge cases.
