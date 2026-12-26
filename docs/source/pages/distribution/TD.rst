TD - Triangular Discrimination
==============================

Weight squared mass differences by the reciprocal of pooled mass.
Use ``triangular_discrimination()`` or ``TD()``.

.. math::

    \sum_{p_i+q_i>0}\frac{(p_i-q_i)^2}{p_i+q_i}

The two vectors must describe corresponding bins. Each is normalized independently.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.TD(), 5))  # 0.16667

See :doc:`../distribution` for notation, input formats and edge cases.
