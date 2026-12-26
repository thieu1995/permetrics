IPCW - Uno concordance index
============================

Uno concordance corrects for right censoring, optionally truncating event times at tau.
Use ``concordance_index_ipcw()`` or ``IPCW()``.

.. math::

    \frac{\sum_{(i,j)\in P}w_i h(r_i,r_j)}{\sum_{(i,j)\in P}w_i},\quad w_i=I(T_i<\tau)/G(T_i)^2

The second subject leaves follow-up at time two without an observed event.

.. code-block:: python

    from permetrics import SurvivalAnalysisMetric

    metric = SurvivalAnalysisMetric(
        [1, 2, 3, 4], [4, 1, 2, 3], event_observed=[1, 0, 1, 1],
        times=[1, 3], survival_probabilities=[[0.4, 0.1], [1, 0.8], [1, 0.5], [1, 0.8]],
    )
    print(round(metric.IPCW(), 5))  # 0.57143

See :doc:`../survival_analysis` for notation, input formats and edge cases.
