NFS - Number Of Selected Features
=================================

Number of features selected per run, averaged by default.
Use ``number_of_selected_features()`` or ``NFS()``.

.. math::

    |S_i|

Each row is a selection run. The same candidate feature occupies the same column in
every run.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.NFS(), 5))  # 2.0

See :doc:`../feature_selection` for notation, input formats and edge cases.
