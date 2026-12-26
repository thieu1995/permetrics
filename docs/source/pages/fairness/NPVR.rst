NPVR - Negative predictive value ratio
======================================

Ratio of the smallest to the largest of the negative predictive values.
Use ``negative_predictive_value_ratio()`` or ``NPVR()``.

.. math::

    \rho(\mathrm{NPV})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.NPVR(), 5))  # 0.5

See :doc:`../fairness` for notation, input formats and edge cases.
