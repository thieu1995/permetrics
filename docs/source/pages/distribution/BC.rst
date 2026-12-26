BC - Bhattacharyya Coefficient
==============================

Measure overlap by summing geometric means of the masses.
Use ``bhattacharyya_coefficient()`` or ``BC()``.

.. math::

    \sum_i\sqrt{p_i q_i}

The two vectors must describe corresponding bins. Each is normalized independently.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.BC(), 5))  # 0.95711

See :doc:`../distribution` for notation, input formats and edge cases.
