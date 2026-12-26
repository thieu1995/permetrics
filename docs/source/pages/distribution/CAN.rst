CAN - Canberra Distance
=======================

Sum relative per-bin differences and skip bins empty in both distributions.
Use ``canberra_distance()`` or ``CAN()``.

.. math::

    \sum_{p_i+q_i>0}|p_i-q_i|/(p_i+q_i)

Each bin contributes according to its mass. The positions of the bins do not affect
this score.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.CAN(), 5))  # 0.66667

See :doc:`../distribution` for notation, input formats and edge cases.
