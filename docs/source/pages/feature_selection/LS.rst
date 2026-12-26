LS - Lustgarten Stability
=========================

Normalize excess overlap by the feasible overlap range for each pair.
Use ``lustgarten_stability()`` or ``LS()``.

.. math::

    \left\langle\frac{r-ab/d}{\min(a,b)-\max(0,a+b-d)}\right\rangle

The example averages over three runs with four features. Stability uses the
selections alone and treats the reference mask as optional.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.LS(), 5))  # 0.16667

See :doc:`../feature_selection` for notation, input formats and edge cases.
