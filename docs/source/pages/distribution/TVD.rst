TVD - Total Variation Distance
==============================

Maximum probability difference over all subsets of bins.
Use ``total_variation_distance()`` or ``TVD()``.

.. math::

    \tfrac12\sum_i |p_i-q_i|

The two vectors must describe corresponding bins. Each is normalized independently.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.TVD(), 5))  # 0.25

See :doc:`../distribution` for notation, input formats and edge cases.
