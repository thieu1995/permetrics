JD - Jeffreys Divergence
========================

Sum both directions of KL divergence, also used as the population stability index.
Use ``jeffreys_divergence()`` or ``JD()``.

.. math::

    D_{\rm KL}(p\Vert q)+D_{\rm KL}(q\Vert p)

Logarithms use base e by default. Choose ``base=2`` for bits.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.JD(), 5))  # 0.34657

See :doc:`../distribution` for notation, input formats and edge cases.
