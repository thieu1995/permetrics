Fairness Metrics
================

Compare positive decision rates between two groups without outcome labels.

.. code-block:: python

    from permetrics import FairnessMetric

    metric = FairnessMetric(y_pred=[0, 1, 1, 1], sensitive_features=["a", "a", "b", "b"])
    print(metric.DPD())  # 0.5
    print(metric.DPR())  # 0.5

See :doc:`/pages/fairness` for input options, formulas and examples.
