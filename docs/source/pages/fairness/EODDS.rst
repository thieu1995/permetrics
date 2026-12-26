EODDS - Equalized odds difference
=================================

Worst of the true and false positive rate differences.
Use ``equalized_odds_difference()`` or ``EODDS()``.

.. math::

    \max(\Delta(TPR),\Delta(FPR))

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.EODDS(), 5))  # 0.5

See :doc:`../fairness` for notation, input formats and edge cases.
