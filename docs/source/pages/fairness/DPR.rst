DPR - Demographic parity ratio
==============================

Ratio of the smallest to the largest of the selection rates.
Use ``demographic_parity_ratio()`` or ``DPR()``.

.. math::

    \rho(\mathrm{SR})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.DPR(), 5))  # 0.66667

See :doc:`../fairness` for notation, input formats and edge cases.
