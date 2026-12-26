JSDIST - Jensen-Shannon Distance
================================

Take the square root of Jensen-Shannon divergence to obtain a metric.
Use ``jensen_shannon_distance()`` or ``JSDIST()``.

.. math::

    \sqrt{\mathrm{JSD}(p,q)}

Logarithms use base e by default. Choose ``base=2`` for bits.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.JSDIST(), 5))  # 0.20609

See :doc:`../distribution` for notation, input formats and edge cases.
