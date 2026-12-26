Survival Analysis Metrics
=========================

Rank observed events while accounting for a subject censored at time two.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric([1, 2, 3, 4], [4, 1, 2, 3], [1, 0, 1, 1])
    print(metric.CI())  # 0.75
    print(metric.AUC(times=3))  # 0.4

See :doc:`/pages/survival_analysis` for input options, formulas and examples.
