SS - Specificity
================

What fraction of normal samples stay quiet?
Use ``specificity_score()`` or ``SS()``.

.. math::

    \mathrm{SS} = \frac{TN}{TN+FP}

Three of the four normal samples have scores below the cutoff. With normal samples
present, specificity and :doc:`FPR` sum to one.

.. code-block:: python

    from permetrics import AnomalyDetectionMetric

    metric = AnomalyDetectionMetric(
        y_true=[0, 1, 1, 1, 0, 1, 0, 0],
        y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    )
    print(round(metric.SS(), 4))  # 0.75

See :doc:`../anomaly_detection` for input shapes, conventions and edge cases.
