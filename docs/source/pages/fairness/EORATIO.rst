EORATIO - Equalized odds ratio
==============================

Smaller of the true and false positive rate ratios.
Use ``equalized_odds_ratio()`` or ``EORATIO()``.

.. math::

    \min(\rho(TPR),\rho(FPR))

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.EORATIO(), 5))  # 0.5

See :doc:`../fairness` for notation, input formats and edge cases.
