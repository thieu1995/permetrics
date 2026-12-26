CE - Cross Entropy
==================

Expected negative log probability assigned by q to outcomes drawn from p.
Use ``cross_entropy()`` or ``CE()``.

.. math::

    -\sum_i p_i\log q_i

For a fixed reference p, the smallest cross entropy is its entropy H(p),
achieved when q equals p. Logarithms use base e by default. Choose
``base=2`` for bits.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.CE(), 5))  # 1.21301

See :doc:`../distribution` for notation, input formats and edge cases.
