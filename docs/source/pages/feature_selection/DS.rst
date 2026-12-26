DS - Dice Stability
===================

Average pairwise Dice similarity between selected feature sets.
Use ``dice_stability()`` or ``DS()``.

.. math::

    \left\langle 2r/(a+b)\right\rangle

The example averages over three runs with four features. Stability uses the
selections alone and treats the reference mask as optional.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.DS(), 5))  # 0.66667

See :doc:`../feature_selection` for notation, input formats and edge cases.
