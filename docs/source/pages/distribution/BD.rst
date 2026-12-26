BD - Bhattacharyya Distance
===========================

Negative natural log of the Bhattacharyya coefficient, infinite for disjoint supports.
Use ``bhattacharyya_distance()`` or ``BD()``.

.. math::

    -\ln \mathrm{BC}(p,q)

The two vectors must describe corresponding bins. Each is normalized independently.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.BD(), 5))  # 0.04384

See :doc:`../distribution` for notation, input formats and edge cases.
