TauI - Tau Index
================

Use ``tau_index()`` or ``TauI()`` to evaluate a partition from ``X`` and
``y_pred``. The index compares Euclidean distances using the same strict
counts :math:`S_+` and :math:`S_-` as :doc:`GAI`.

Let :math:`N_W` and :math:`N_B` count within-cluster and between-cluster
sample pairs. There are :math:`N_T = N_W + N_B` distances. Following
equation (101) in section 1.2.23 of the
`clusterCrit vignette <https://cran.r-project.org/web/packages/clusterCrit/vignettes/clusterCrit.pdf>`_,
the index is

.. math::

    \tau = \frac{S_+ - S_-}{\sqrt{N_W N_B \binom{N_T}{2}}}.

Tied distances contribute zero to the numerator and remain in the denominator.
Higher values indicate better separation. The index lies in [-1, 1], and
its attainable maximum depends on the number and sizes of clusters.

.. code-block:: python

    from permetrics import ClusteringMetric

    cm = ClusteringMetric(X=[[0], [1], [9], [10]], y_pred=[0, 0, 1, 1])
    print(round(cm.TauI(), 4))  # 0.7303

Here both within-cluster distances are shorter than all four between-cluster
distances. The eight favorable comparisons give :math:`8 / \sqrt{120}`.

With only one cluster or only singleton clusters, the denominator is zero.
The default result is ``0.0``. Set ``finite_value`` to choose another fallback
or ``force_finite=False`` to raise ``ValueError``.
For comparison of two label vectors, see :doc:`TauS`.
