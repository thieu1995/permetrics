ERRD - Error rate difference
============================

Largest absolute difference between misclassification rates.
Use ``error_rate_difference()`` or ``ERRD()``.

.. math::

    \Delta(\mathrm{ERR})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.ERRD(), 5))  # 0.25

See :doc:`../fairness` for notation, input formats and edge cases.
