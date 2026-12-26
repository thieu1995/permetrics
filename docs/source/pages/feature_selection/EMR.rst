EMR - Exact Match Ratio
=======================

Fraction of runs recovering the entire reference subset exactly.
Use ``exact_match_ratio()`` or ``EMR()``.

.. math::

    \mathbf{1}\{FP+FN=0\}

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.EMR(), 5))  # 0.66667

See :doc:`../feature_selection` for notation, input formats and edge cases.
