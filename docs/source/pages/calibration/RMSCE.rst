RMSCE - Root mean squared calibration error
===========================================

Root mean squared calibration gap weighted by bin frequency.
Use ``root_mean_squared_calibration_error()`` or ``RMSCE()``.

.. math::

    \sqrt{\sum_b w_b(c_b-a_b)^2}

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.RMSCE(), 5))  # 0.25495

See :doc:`../calibration` for notation, input formats and edge cases.
