DXY - Somers' D
===============

Rescale Harrell concordance so chance ranking scores zero.
Use ``somers_d()`` or ``DXY()``.

.. math::

    2\,CI-1

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(round(metric.DXY(), 5))  # 0.5

See :doc:`../survival_analysis` for notation, input formats and edge cases.
