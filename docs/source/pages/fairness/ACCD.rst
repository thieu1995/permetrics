ACCD - Accuracy difference
==========================

Largest absolute difference between group accuracies.
Use ``accuracy_difference()`` or ``ACCD()``.

.. math::

    \Delta(\mathrm{ACC})

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.ACCD(), 5))  # 0.25

See :doc:`../fairness` for notation, input formats and edge cases.
