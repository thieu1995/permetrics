Feature Selection Metrics
=========================

Measure stability between runs even without a reference subset. Each column represents the same candidate feature in every run.

.. code-block:: python

    from permetrics import FeatureSelectionMetric

    metric = FeatureSelectionMetric(y_pred=[[1, 1, 0, 0], [1, 0, 1, 0]])
    print(metric.selection_frequency().tolist())  # [1.0, 0.5, 0.5, 0.0]
    print(metric.KI())  # 0.0

See :doc:`/pages/feature_selection` for input options, formulas and examples.
