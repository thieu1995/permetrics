SCE - Static calibration error
==============================

Mean classwise calibration error using fixed-width probability bins.
Use ``static_calibration_error()`` or ``SCE()``.

.. math::

    \frac{1}{K}\sum_k\sum_b w_{kb}|c_{kb}-a_{kb}|

Compare probability errors before and after binning.

.. code-block:: python

    from permetrics import CalibrationMetric

    metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
    print(round(metric.SCE(), 5))  # 0.25

See :doc:`../calibration` for notation, input formats and edge cases.
