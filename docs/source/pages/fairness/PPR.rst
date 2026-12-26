PPR - Predictive parity ratio
=============================

Ratio of the smallest to the largest of the positive predictive values.
Use ``predictive_parity_ratio()`` or ``PPR()``.

.. math::

    \rho(\mathrm{PPV})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.PPR(), 5))  # 0.75

See :doc:`../fairness` for notation, input formats and edge cases.
