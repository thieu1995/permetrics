AUC - ROC AUC
=============

How reliably do anomalies outrank normal observations?
Use ``roc_auc_score()`` or ``AUC()``.

.. math::

    \mathrm{AUC} = \Pr(s_+ > s_-)+\tfrac12\Pr(s_+=s_-)

With larger scores treated as more anomalous, compare a random anomaly with a random
normal sample. Reverse the ordering for ``higher_is_anomaly=False``. The example wins
13 of 16 pairs. A missing class gives ``zero_division``.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.AUC(), 4))  # 0.8125

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
