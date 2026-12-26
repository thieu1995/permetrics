HI - Histogram Intersection
===========================

Total probability shared by both histograms.
Use ``histogram_intersection()`` or ``HI()``.

.. math::

    \sum_i\min(p_i,q_i)

The two vectors must describe corresponding bins. Each is normalized independently.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.HI(), 5))  # 0.75

See :doc:`../distribution` for notation, input formats and edge cases.
