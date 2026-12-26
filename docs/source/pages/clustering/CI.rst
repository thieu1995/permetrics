CI - C Index
============

``c_index()`` evaluates the compactness of predicted clusters using
Euclidean distances (section 1.2.3 of :cite:`desgraupes2013clustering`).
Let :math:`m` be the number of within-cluster sample pairs and :math:`S_W`
the sum of their distances. Across all sample pairs, sum the :math:`m`
smallest distances to get :math:`S_{\min}` and the :math:`m` largest to
get :math:`S_{\max}`.

.. math::

    C = \frac{S_W-S_{\min}}{S_{\max}-S_{\min}}.

Lower values are better. A value of zero means the within-cluster pairs
attain the smallest possible sum. If both extremes coincide, the index
is undefined. This includes a single cluster, all singletons or all
distances equal. The default fallback is ``1.0``. Use ``finite_value``
to override it or ``force_finite=False`` to raise ``ValueError``.

.. code-block:: python

    from permetrics import ClusteringMetric

    metric = ClusteringMetric(X=[[0], [1], [9], [10]], y_pred=[0, 0, 1, 1])
    print(metric.CI())  # 0.0
    print(round(metric.CI(y_pred=[0, 1, 0, 1]), 4))  # 0.9412

This internal index is distinct from the regression :doc:`../regression/CI`.
It stores one distance per unordered pair, using quadratic memory.
