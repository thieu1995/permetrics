SR - Selection Ratio
====================

Share of the full candidate universe retained per run.
Use ``selection_ratio()`` or ``SR()``.

.. math::

    |S_i|/d

Each row is a selection run. The same candidate feature occupies the same column in
every run.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.SR(), 5))  # 0.5

See :doc:`../feature_selection` for notation, input formats and edge cases.
