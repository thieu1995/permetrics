JS - Jaccard Stability
======================

Average the intersection over union of selected subsets over distinct run pairs.
Use ``jaccard_stability()`` or ``JS()``.

.. math::

    \left\langle r/(a+b-r)\right\rangle

The example averages over three runs with four features. Stability uses the
selections alone and treats the reference mask as optional.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.JS(), 5))  # 0.55556

See :doc:`../feature_selection` for notation, input formats and edge cases.
