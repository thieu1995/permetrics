KLD - Kullback-Leibler Divergence
=================================

Information lost when q approximates p. Positive p with zero q gives infinity.
Use ``kullback_leibler_divergence()`` or ``KLD()``.

.. math::

    \sum_i p_i\log(p_i/q_i)

Logarithms use base e by default. Choose ``base=2`` for bits.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.KLD(), 5))  # 0.17329

See :doc:`../distribution` for notation, input formats and edge cases.
