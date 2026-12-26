ED - Energy Distance
====================

Energy distance on the real line using the square-root convention.
Use ``energy_distance()`` or ``ED()``.

.. math::

    \sqrt{2\sum_{i<m}(F_i-G_i)^2(x_{i+1}-x_i)}

By default the bins sit at positions 0, 1 and 2. Supply ``support`` for other
coordinates.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.ED(), 5))  # 0.5

See :doc:`../distribution` for notation, input formats and edge cases.
