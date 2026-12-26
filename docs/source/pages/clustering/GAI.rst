GAI - Baker-Hubert Gamma Index
==============================

Use ``gamma_index()`` or ``GAI()`` to assess one partition using the feature
matrix ``X`` and predicted labels ``y_pred``. No reference labels are required.

For every unordered pair of samples, compute the Euclidean distance. Compare
each within-cluster distance with every between-cluster distance. Count a
comparison as :math:`S_+` if the within-cluster distance is smaller and
:math:`S_-` if it is larger. Equal distances contribute to neither count.

.. math::

    \Gamma = \frac{S_+ - S_-}{S_+ + S_-}

The index ranges from -1 to 1. A value of 1 means every strict comparison
favors the clustering. If all comparisons tie, all samples belong to one
cluster, or every cluster is a singleton, the denominator is zero.
The default result is ``0.0``. Set ``finite_value`` to choose another fallback
or ``force_finite=False`` to raise ``ValueError``.

.. code-block:: python

    from permetrics import ClusteringMetric

    cm = ClusteringMetric(X=[[0], [1], [9], [10]], y_pred=[0, 0, 1, 1])
    print(cm.GAI())  # 1.0
    print(cm.gamma_index(y_pred=[0, 1, 0, 1]))  # -0.5

The implementation sorts within-cluster distances and uses binary searches
to count comparisons. It uses quadratic storage in the number of samples.

See section 1.2.8 of the `clusterCrit vignette <https://cran.r-project.org/web/packages/clusterCrit/vignettes/clusterCrit.pdf>`_
and the `GraphPad Gamma guide <https://www.graphpad.com/guides/prism/latest/statistics/stat_clustering_gamma.htm>`_.
For comparison of two label vectors, see :doc:`GAS` and :doc:`HGS`.
