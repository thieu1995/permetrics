VIS - Variation of Information Score
====================================

``variation_of_information_score()`` measures how much information is
lost or gained when switching between two partitions :cite:`meila2007comparing`.
It requires ``y_true`` and ``y_pred``. The partitions may have different
numbers of clusters and different label types.

.. math::

    \mathrm{VI}(U,V) = H(U\mid V) + H(V\mid U).

Base-2 logarithms give a distance in bits. Lower is better. Identical
partitions have distance zero even if their labels differ. Splitting
each cluster into two equal parts adds one bit. The method uses only
observed label combinations, avoiding a dense contingency table.

.. code-block:: python

    from permetrics import ClusteringMetric

    metric = ClusteringMetric(y_true=["A", "A", "B", "B"], y_pred=[1, 1, 0, 0])
    print(metric.VIS())  # 0.0
    print(metric.VIS(y_pred=[1, 2, 3, 4]))  # 1.0

See also `mcclust's VI distance <https://search.r-project.org/CRAN/refmans/mcclust/html/vi.dist.html>`_.
