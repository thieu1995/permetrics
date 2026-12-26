WD - Wasserstein Distance
=========================

First Wasserstein distance on an ordered one-dimensional support.
Use ``wasserstein_distance()`` or ``WD()``.

.. math::

    \sum_{i<m}|F_i-G_i|(x_{i+1}-x_i)

By default the bins sit at positions 0, 1 and 2. Supply ``support`` for other
coordinates.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.WD(), 5))  # 0.5

See :doc:`../distribution` for notation, input formats and edge cases.
