BIAS - Calibration bias
=======================

Signed mean confidence minus observed frequency. Positive values indicate overprediction.
Use ``calibration_bias()`` or ``BIAS()``.

.. math::

    \sum_b w_b(c_b-a_b)

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.BIAS(), 5))  # -0.25

See :doc:`../calibration` for notation, input formats and edge cases.
