Calibration Metrics
===================

Inspect confidence errors separately from mean squared probability error.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.ECE(), 4))  # 0.25
    print(round(metric.BS(), 4))  # 0.15

See :doc:`/pages/calibration` for input options, formulas and examples.
