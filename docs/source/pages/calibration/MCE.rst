MCE - Maximum calibration error
===============================

Largest absolute gap among occupied bins.
Use ``maximum_calibration_error()`` or ``MCE()``.

.. math::

    \max_b|c_b-a_b|

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.MCE(), 5))  # 0.3

See :doc:`../calibration` for notation, input formats and edge cases.
