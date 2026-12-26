RKLD - Reverse Kullback-Leibler Divergence
==========================================

Exchange the roles of the two distributions in KL divergence.
Use ``reverse_kullback_leibler_divergence()`` or ``RKLD()``.

.. math::

    \sum_i q_i\log(q_i/p_i)

Logarithms use base e by default. Choose ``base=2`` for bits.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.RKLD(), 5))  # 0.17329

See :doc:`../distribution` for notation, input formats and edge cases.
