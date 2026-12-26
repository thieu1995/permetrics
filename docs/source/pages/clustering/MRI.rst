MRI - McClain-Rao Index
=======================

``mcclain_rao_index()`` compares the mean Euclidean distance within
clusters to the mean distance between clusters
(section 1.2.14 of :cite:`desgraupes2013clustering`).
For within-cluster and between-cluster distance totals :math:`S_W,S_B`
and pair counts :math:`N_W,N_B`,

.. math::

    \mathrm{MRI} = \frac{S_W/N_W}{S_B/N_B}.

Smaller values indicate more compact clusters relative to their separation.
A value above 1 means that within-cluster distances are larger on average.
If either type of pair is absent or the between-cluster mean is zero,
the default fallback is ``1e10``. Set ``finite_value`` to change the fallback
or ``force_finite=False`` to raise ``ValueError``.

.. code-block:: python

    from permetrics import ClusteringMetric

    metric = ClusteringMetric(X=[[0], [1], [9], [10]], y_pred=[0, 0, 1, 1])
    print(round(metric.MRI(), 4))  # 0.1111
    print(metric.MRI(y_pred=[0, 1, 0, 1]))  # 1.8

The computation uses quadratic memory for pairwise distances.
