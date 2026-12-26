MCC - Matthews Correlation Coefficient
======================================

Correlation between selected and relevant feature membership.
Use ``matthews_correlation_coefficient()`` or ``MCC()``.

.. math::

    \frac{TP\,TN-FP\,FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}

The first and third runs recover the reference exactly. The second misses one
relevant feature and adds one irrelevant feature.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric([1, 1, 0, 0], [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    print(round(metric.MCC(), 5))  # 0.66667

See :doc:`../feature_selection` for notation, input formats and edge cases.
