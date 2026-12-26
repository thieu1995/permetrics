PPD - Predictive parity difference
==================================

Largest absolute difference between positive predictive values.
Use ``predictive_parity_difference()`` or ``PPD()``.

.. math::

    \Delta(\mathrm{PPV})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.PPD(), 5))  # 0.16667

See :doc:`../fairness` for notation, input formats and edge cases.
