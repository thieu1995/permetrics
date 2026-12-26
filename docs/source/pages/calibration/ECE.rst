ECE - Expected calibration error
================================

Mean absolute calibration gap weighted by bin frequency.
Use ``expected_calibration_error()`` or ``ECE()``.

.. math::

    \sum_b w_b|c_b-a_b|

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.ECE(), 5))  # 0.25

See :doc:`../calibration` for notation, input formats and edge cases.
