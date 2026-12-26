HD - Hellinger Distance
=======================

Normalized Euclidean distance between square-root probabilities.
Use ``hellinger_distance()`` or ``HD()``.

.. math::

    \sqrt{\tfrac12\sum_i(\sqrt{p_i}-\sqrt{q_i})^2}

The two vectors must describe corresponding bins. Each is normalized independently.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.HD(), 5))  # 0.20711

See :doc:`../distribution` for notation, input formats and edge cases.
