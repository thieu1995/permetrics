GPI - G-plus Index
==================

``gplus_index()`` measures how frequently a within-cluster distance is
strictly larger than a between-cluster distance. The inputs are ``X``
and ``y_pred``. For the external comparison of two partitions, see :doc:`GPS`.

Let :math:`S_-` count strict discordances as in :doc:`GAI`.
With :math:`N_T=\binom{n}{2}` Euclidean distances, the denominator counts
**all** unordered pairs of distances (section 1.2.10 of
:cite:`desgraupes2013clustering`).

.. math::

    G^+ = \frac{S_-}{\binom{N_T}{2}}.

Lower is better. Equal distances do not count as discordances.
PerMetrics requires both within-cluster and between-cluster pairs.
If a pair type is missing, it returns ``finite_value`` (default ``1.0``)
or raises ``ValueError`` with ``force_finite=False``.

.. code-block:: python

    from permetrics import ClusteringMetric

    metric = ClusteringMetric(X=[[0], [1], [9], [10]], y_pred=[0, 0, 1, 1])
    print(metric.GPI())  # 0.0
    print(metric.GPI(y_pred=[0, 1, 0, 1]))  # 0.4

The index uses the same sorting and binary search as :doc:`GAI`, with
quadratic storage for distances.
