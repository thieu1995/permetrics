EOD - Equal opportunity difference
==================================

Largest absolute difference between true positive rates.
Use ``equal_opportunity_difference()`` or ``EOD()``.

.. math::

    \Delta(\mathrm{TPR})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.EOD(), 5))  # 0.5

See :doc:`../fairness` for notation, input formats and edge cases.
