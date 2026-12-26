ERRR - Error rate ratio
=======================

Ratio of the smallest to the largest of the misclassification rates.
Use ``error_rate_ratio()`` or ``ERRR()``.

.. math::

    \rho(\mathrm{ERR})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.ERRR(), 5))  # 0.5

See :doc:`../fairness` for notation, input formats and edge cases.
