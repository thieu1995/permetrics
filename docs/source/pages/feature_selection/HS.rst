HS - Hamming Stability
======================

Average the fraction of features whose membership agrees across two runs.
Use ``hamming_stability()`` or ``HS()``.

.. math::

    \left\langle 1-(a+b-2r)/d\right\rangle

The example averages over three runs with four features. Stability uses the
selections alone and treats the reference mask as optional.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.HS(), 5))  # 0.66667

See :doc:`../feature_selection` for notation, input formats and edge cases.
