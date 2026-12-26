KS - Kolmogorov-Smirnov Distance
================================

Largest absolute CDF difference, without a significance test.
Use ``kolmogorov_smirnov_distance()`` or ``KS()``.

.. math::

    \max_i|F_i-G_i|

By default the bins sit at positions 0, 1 and 2. Supply ``support`` for other
coordinates.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.KS(), 5))  # 0.25

See :doc:`../distribution` for notation, input formats and edge cases.
