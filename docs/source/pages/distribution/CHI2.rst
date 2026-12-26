CHI2 - Pearson Chi-Square Divergence
====================================

Pearson divergence using q as reference. A missing reference bin can give infinity.
Use ``pearson_chi_square_divergence()`` or ``CHI2()``.

.. math::

    \sum_i (p_i-q_i)^2/q_i

The two vectors must describe corresponding bins. Each is normalized independently.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.CHI2(), 5))  # 0.375

See :doc:`../distribution` for notation, input formats and edge cases.
