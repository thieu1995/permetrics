OS - Ochiai Stability
=====================

Average cosine similarity between binary selection vectors.
Use ``ochiai_stability()`` or ``OS()``.

.. math::

    \left\langle r/\sqrt{ab}\right\rangle

The example averages over three runs with four features. Stability uses the
selections alone and treats the reference mask as optional.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.OS(), 5))  # 0.66667

See :doc:`../feature_selection` for notation, input formats and edge cases.
