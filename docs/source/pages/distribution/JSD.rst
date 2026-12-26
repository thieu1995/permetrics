JSD - Jensen-Shannon Divergence
===============================

Average the two KL divergences to the midpoint distribution.
Use ``jensen_shannon_divergence()`` or ``JSD()``.

.. math::

    \tfrac12(D_{\rm KL}(p\Vert m)+D_{\rm KL}(q\Vert m)),\quad m=(p+q)/2

Logarithms use base e by default. Choose ``base=2`` for bits.

.. code-block:: python

    from permetrics import DistributionMetric

    metric = DistributionMetric([0.5, 0.25, 0.25], [0.25, 0.25, 0.5])
    print(round(metric.JSD(), 5))  # 0.04247

See :doc:`../distribution` for notation, input formats and edge cases.
