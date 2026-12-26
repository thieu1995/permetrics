FPRD - False positive rate difference
=====================================

Largest absolute difference between false positive rates.
Use ``false_positive_rate_difference()`` or ``FPRD()``.

.. math::

    \Delta(\mathrm{FPR})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.FPRD(), 5))  # 0.0

See :doc:`../fairness` for notation, input formats and edge cases.
