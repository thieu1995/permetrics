TI - Theil index
================

Individual benefit inequality relative to the weighted mean benefit.
Use ``theil_index()`` or ``TI()``.

.. math::

    \sum_i w_i z_i\log z_i/\sum_i w_i,\quad z_i=(1+\hat y_i-y_i)/\bar b

Compare the same binary decisions using selection and error rates.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 1, 1, 0],
        sensitive_features=["a"] * 4 + ["b"] * 4,
    )
    print(round(metric.TI(), 5))  # 0.19028

See :doc:`../fairness` for notation, input formats and edge cases.
