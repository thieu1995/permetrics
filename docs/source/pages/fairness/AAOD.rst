AAOD - Average absolute odds difference
=======================================

Mean of the true and false positive rate gaps.
Use ``average_absolute_odds_difference()`` or ``AAOD()``.

.. math::

    (\Delta(TPR)+\Delta(FPR))/2

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.AAOD(), 5))  # 0.25

See :doc:`../fairness` for notation, input formats and edge cases.
