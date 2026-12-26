FPRR - False positive rate ratio
================================

Ratio of the smallest to the largest of the false positive rates.
Use ``false_positive_rate_ratio()`` or ``FPRR()``.

.. math::

    \rho(\mathrm{FPR})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.FPRR(), 5))  # 1.0

See :doc:`../fairness` for notation, input formats and edge cases.
